"""
BlindAssist — Unified Live Pipeline (ESP32-CAM MJPEG & Laptop Webcam)

Integrates all modular BlindAssist components:
- YOLODetector (verified device + warmup + per-stage timings)
- ObjectTracker (temporal confirmation + 2-frame zone hysteresis)
- AnnouncementManager (center-first priority + non-repetitive cooldown)
- Modular English ("en") and Roman Urdu ("ur-roman") speech formatters
- Non-blocking pyttsx3 TTS worker with live mute/language toggle
- PerformanceMonitor (model-only FPS vs effective end-to-end FPS)
- Latest-frame background MJPEG reader (prevents stale TCP buffer lag)

Usage:
    # ESP32-CAM with explicit IP (English first):
    python camera/esp32_stream_receiver.py --source esp32 --ip 192.168.0.105

    # ESP32-CAM with automatic ARP MAC discovery:
    python camera/esp32_stream_receiver.py --source esp32 --auto-ip

    # Laptop webcam comparison mode:
    python camera/esp32_stream_receiver.py --source webcam --lang en

    # Headless benchmark (saves telemetry JSON + sample annotated frame):
    python camera/esp32_stream_receiver.py --source esp32 --ip 192.168.0.105 --headless --max-frames 30 --save-report reports/esp32_benchmark.json --save-sample reports/esp32_sample.jpg

Controls (window mode):
    Q — Quit safely and print session telemetry
    M — Toggle audio mute / unmute
    L — Switch speech language (English <-> Roman Urdu)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import queue
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

# Ensure project root is importable when invoked as `python camera/esp32_stream_receiver.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import requests
from PIL import Image

from config.settings import DetectionConfig, SpeechConfig, ZoneConfig
from detection.object_tracker import ObjectTracker, TrackedObject
from detection.yolo_detector import YOLODetector
from intelligence.announcement_manager import AnnouncementManager
from utils.metrics import FrameTiming, PerformanceMonitor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("BlindAssist")

DEFAULT_ESP32_MAC = "fc-e8-c0-a5-f8-78"
SOI = b"\xff\xd8"
EOI = b"\xff\xd9"


def parse_arp_for_mac(arp_text: str, mac: str) -> Optional[str]:
    """Extract IPv4 address matching a MAC address from `arp -a` output."""
    target = mac.strip().lower().replace(":", "-")
    for line in arp_text.splitlines():
        lower = line.lower().replace(":", "-")
        if target in lower:
            match = re.search(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", line)
            if match:
                return match.group(1)
    return None


def discover_esp32_ip(mac: str = DEFAULT_ESP32_MAC) -> Optional[str]:
    """Look up ESP32-CAM IPv4 address in the local Windows ARP table."""
    try:
        out = subprocess.check_output(["arp", "-a"], text=True, timeout=5)
        return parse_arp_for_mac(out, mac)
    except Exception as exc:
        log.warning("ARP discovery failed: %s", exc)
        return None


def extract_jpegs_from_chunks(chunks: Iterator[bytes]) -> Iterator[bytes]:
    """Pure byte-stream JPEG extractor for MJPEG streams (unit-testable)."""
    buf = bytearray()
    for chunk in chunks:
        if not chunk:
            continue
        buf.extend(chunk)
        # Guard against runaway buffer if stream sends corrupt non-JPEG bytes
        if len(buf) > 2 * 1024 * 1024:
            soi_idx = buf.rfind(SOI)
            buf = buf[soi_idx:] if soi_idx != -1 else bytearray()
            continue

        while True:
            start = buf.find(SOI)
            if start == -1:
                buf.clear()
                break
            end = buf.find(EOI, start + 2)
            if end == -1:
                if start > 0:
                    del buf[:start]
                break
            jpeg = bytes(buf[start : end + 2])
            del buf[: end + 2]
            yield jpeg


@dataclass
class RawFrame:
    """Latest captured frame from camera source."""

    bgr: np.ndarray
    captured_at: float
    capture_ms: float
    jpeg_bytes: int = 0


class LatestFrameBuffer:
    """Thread-safe single-slot buffer that always keeps only the newest frame."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._frame: Optional[RawFrame] = None
        self._seq: int = 0
        self._closed: bool = False
        self.frames_received: int = 0
        self.frames_dropped: int = 0

    def put(self, frame: RawFrame) -> None:
        with self._cond:
            if self._frame is not None:
                self.frames_dropped += 1
            self._frame = frame
            self._seq += 1
            self.frames_received += 1
            self._cond.notify_all()

    def get_latest(self, last_seq: int, timeout_s: float = 2.0) -> Tuple[Optional[RawFrame], int]:
        with self._cond:
            deadline = time.monotonic() + timeout_s
            while self._seq == last_seq and not self._closed:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None, last_seq
                self._cond.wait(timeout=remaining)
            if self._closed or self._frame is None or self._seq == last_seq:
                return None, last_seq
            frame = self._frame
            self._frame = None
            return frame, self._seq

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


class ESP32StreamReader:
    """Background MJPEG reader with automatic reconnection and zero backlog."""

    def __init__(self, esp32_ip: str, timeout_s: float = 8.0, reconnect_delay_s: float = 2.0) -> None:
        self.esp32_ip = esp32_ip
        self.stream_url = f"http://{esp32_ip}/stream"
        self.status_url = f"http://{esp32_ip}/status"
        self.timeout_s = timeout_s
        self.reconnect_delay_s = reconnect_delay_s
        self.buffer = LatestFrameBuffer()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.reconnects: int = 0
        self.decode_errors: int = 0

    def fetch_status(self) -> Optional[Dict]:
        """Fetch /status JSON from ESP32-CAM before opening the blocking MJPEG stream."""
        try:
            resp = requests.get(self.status_url, timeout=3.0)
            resp.raise_for_status()
            return resp.json()
        except Exception as exc:
            log.warning("Could not fetch ESP32 /status: %s", exc)
            return None

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="esp32-mjpeg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.buffer.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        session = requests.Session()
        while not self._stop.is_set():
            try:
                log.info("Connecting to ESP32-CAM stream: %s", self.stream_url)
                with session.get(
                    self.stream_url,
                    stream=True,
                    timeout=(self.timeout_s, self.timeout_s),
                    headers={"Connection": "keep-alive"},
                ) as resp:
                    resp.raise_for_status()
                    log.info("ESP32-CAM MJPEG stream connected.")
                    t_prev = time.perf_counter()
                    # Small 1KB chunk size flushes JPEG frames immediately without blocking for EOF
                    for jpeg in extract_jpegs_from_chunks(resp.iter_content(chunk_size=1024)):
                        if self._stop.is_set():
                            return
                        t_recv = time.perf_counter()
                        arr = np.frombuffer(jpeg, dtype=np.uint8)
                        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if bgr is None:
                            self.decode_errors += 1
                            continue
                        cap_ms = (t_recv - t_prev) * 1000.0
                        t_prev = t_recv
                        self.buffer.put(
                            RawFrame(
                                bgr=bgr,
                                captured_at=time.monotonic(),
                                capture_ms=cap_ms,
                                jpeg_bytes=len(jpeg),
                            )
                        )
            except Exception as exc:
                if self._stop.is_set():
                    return
                self.reconnects += 1
                if self.reconnects % 3 == 0:
                    new_ip = discover_esp32_ip()
                    if new_ip and new_ip != self.esp32_ip:
                        log.info("ESP32-CAM moved IP %s -> %s (auto-switching)", self.esp32_ip, new_ip)
                        self.esp32_ip = new_ip
                        self.stream_url = f"http://{new_ip}/stream"
                        self.status_url = f"http://{new_ip}/status"
                log.warning(
                    "ESP32-CAM stream error (%s) — reconnecting in %.1fs (attempt #%d)",
                    exc,
                    self.reconnect_delay_s,
                    self.reconnects,
                )
                self._stop.wait(self.reconnect_delay_s)


class WebcamReader:
    """Laptop webcam reader implementing the same LatestFrameBuffer interface."""

    def __init__(self, camera_index: int = 0, width: int = 640, height: int = 480) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.buffer = LatestFrameBuffer()
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.reconnects: int = 0
        self.decode_errors: int = 0

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="webcam-reader", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self.buffer.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        if os.name == "nt":
            cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap.release()
                cap = cv2.VideoCapture(self.camera_index)
        else:
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            log.error("Unable to open laptop webcam index %d", self.camera_index)
            self.buffer.close()
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        try:
            while not self._stop.is_set():
                t0 = time.perf_counter()
                ok, bgr = cap.read()
                cap_ms = (time.perf_counter() - t0) * 1000.0
                if not ok or bgr is None:
                    self.decode_errors += 1
                    time.sleep(0.05)
                    continue
                self.buffer.put(RawFrame(bgr=bgr, captured_at=time.monotonic(), capture_ms=cap_ms))
        finally:
            cap.release()


class SpeechWorker:
    """Non-blocking TTS engine with real busy state and mute control.

    On Windows, uses a persistent Microsoft-signed PowerShell System.Speech
    synthesizer process so it works cleanly even when Application Control
    policies block unsigned pywin32/pywintypes DLLs.
    """

    def __init__(self, enabled: bool = True, rate: int = 165) -> None:
        self.enabled = enabled
        self.muted = not enabled
        self.rate = rate
        self._queue: queue.Queue[Optional[str]] = queue.Queue(maxsize=2)
        self._busy = threading.Event()
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen] = None
        self.utterances_spoken: List[str] = []
        self.errors: int = 0
        self.backend: str = "disabled"
        self._thread: Optional[threading.Thread] = None
        if enabled:
            self._thread = threading.Thread(target=self._run, name="tts-worker", daemon=True)
            self._thread.start()

    @property
    def is_busy(self) -> bool:
        return self._busy.is_set() or not self._queue.empty()

    def toggle_mute(self) -> bool:
        with self._lock:
            self.muted = not self.muted
            return self.muted

    def speak(self, text: str) -> bool:
        """Enqueue speech if unmuted and idle. Returns True if accepted."""
        if not text:
            return False
        with self._lock:
            if self.muted:
                return False
        if not self.enabled:
            self.utterances_spoken.append(text)
            log.info("[SPEAK-DRY] %s", text)
            return True
        if self.is_busy:
            return False
        try:
            self._queue.put_nowait(text)
            return True
        except queue.Full:
            return False

    def stop(self) -> None:
        if self._thread and self._thread.is_alive():
            try:
                self._queue.put_nowait(None)
            except queue.Full:
                pass
            self._thread.join(timeout=3.0)
        if self._proc and self._proc.poll() is None:
            try:
                self._proc.terminate()
            except Exception:
                pass

    def _start_windows_sapi_proc(self) -> subprocess.Popen:
        # Map pyttsx3-style WPM (100..220) to System.Speech Rate (-10..10; 0 is ~165 WPM)
        sapi_rate = max(-5, min(5, round((self.rate - 165) / 15)))
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"$s.Rate = {sapi_rate}; $s.Volume = 100; "
            "[Console]::Out.WriteLine('READY'); [Console]::Out.Flush(); "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "  if ($line -eq '__EXIT__') { break }; "
            "  if ($line.Trim().Length -gt 0) { $s.Speak($line) }; "
            "  [Console]::Out.WriteLine('DONE'); [Console]::Out.Flush(); "
            "}"
        )
        proc = subprocess.Popen(
            ["powershell", "-NoProfile", "-Command", ps_script],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = proc.stdout.readline().strip() if proc.stdout else ""
        if ready != "READY":
            err = proc.stderr.read() if proc.stderr else ""
            proc.terminate()
            raise RuntimeError(f"Windows System.Speech init failed: {err.strip() or ready}")
        return proc

    def _run(self) -> None:
        engine = None
        if os.name == "nt":
            try:
                self._proc = self._start_windows_sapi_proc()
                self.backend = "windows_system_speech"
                log.info("TTS initialized via Windows System.Speech (SAPI).")
            except Exception as exc:
                log.warning("Windows System.Speech failed (%s), trying pyttsx3 fallback...", exc)
                self._proc = None

        if self._proc is None:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", 1.0)
                self.backend = "pyttsx3"
            except Exception as exc:
                log.error("TTS initialization failed: %s", exc)
                self.errors += 1
                return

        try:
            while True:
                text = self._queue.get()
                if text is None:
                    break
                with self._lock:
                    if self.muted:
                        continue
                clean = text.replace("\r", " ").replace("\n", " ").strip()
                if not clean:
                    continue
                self._busy.set()
                try:
                    log.info("[SPEAK] %s", clean)
                    if self._proc is not None and self._proc.stdin and self._proc.stdout:
                        self._proc.stdin.write(clean + "\n")
                        self._proc.stdin.flush()
                        ack = self._proc.stdout.readline().strip()
                        if ack != "DONE":
                            raise RuntimeError(f"Unexpected SAPI worker response: {ack!r}")
                    elif engine is not None:
                        engine.say(clean)
                        engine.runAndWait()
                    self.utterances_spoken.append(clean)
                except Exception as exc:
                    self.errors += 1
                    log.warning("TTS synthesis error: %s", exc)
                finally:
                    self._busy.clear()
        finally:
            if self._proc is not None and self._proc.poll() is None:
                try:
                    if self._proc.stdin:
                        self._proc.stdin.write("__EXIT__\n")
                        self._proc.stdin.flush()
                    self._proc.wait(timeout=2.0)
                except Exception:
                    self._proc.terminate()


def draw_overlay(
    frame: np.ndarray,
    tracks: List[TrackedObject],
    zone_cfg: ZoneConfig,
    summary: Dict,
    last_speech: str,
    language: str,
    muted: bool,
    source_label: str,
) -> np.ndarray:
    """Draw zone guides, tracked bounding boxes, and latency HUD."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]

    # Subtle vertical zone dividers
    x_left = int(w * zone_cfg.left_boundary)
    x_right = int(w * zone_cfg.right_boundary)
    cv2.line(annotated, (x_left, 0), (x_left, h), (90, 90, 90), 1)
    cv2.line(annotated, (x_right, 0), (x_right, h), (90, 90, 90), 1)

    zone_colors = {
        "left": (255, 165, 0),
        "center": (0, 220, 0),
        "right": (0, 120, 255),
    }

    for tr in tracks:
        x1, y1, x2, y2 = tr.box_norm
        px1, py1 = int(x1 * w), int(y1 * h)
        px2, py2 = int(x2 * w), int(y2 * h)
        color = zone_colors.get(tr.zone, (0, 220, 0))
        cv2.rectangle(annotated, (px1, py1), (px2, py2), color, 2)
        tag = f"#{tr.track_id} {tr.label} {tr.confidence:.2f} [{tr.zone}]"
        cv2.putText(
            annotated,
            tag,
            (px1, max(py1 - 6, 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2,
        )

    # Top HUD bar
    cv2.rectangle(annotated, (0, 0), (w, 56), (20, 20, 20), -1)
    hud1 = (
        f"{source_label} | ModelFPS:{summary['model_inference_fps']:.1f} "
        f"EffFPS:{summary['effective_e2e_fps']:.1f} "
        f"Inf:{summary['avg_inference_ms']:.0f}ms E2E:{summary['avg_end_to_end_ms']:.0f}ms"
    )
    hud2 = f"Lang:{language} | Audio:{'MUTED' if muted else 'ON'} | Speech: {last_speech[:55]}"
    cv2.putText(annotated, hud1, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 180), 1)
    cv2.putText(annotated, hud2, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1)
    return annotated


def run_pipeline(args: argparse.Namespace) -> Dict:
    """Run the full BlindAssist live pipeline and return a telemetry summary dict."""
    det_cfg = DetectionConfig(
        model_id=args.model,
        conf_threshold=args.conf,
        imgsz=args.imgsz,
    )
    zone_cfg = ZoneConfig()
    speech_cfg = SpeechConfig(language=args.lang)

    detector = YOLODetector(config=det_cfg)
    device_info = detector.load()
    log.info("YOLO loaded: %s", device_info)

    tracker = ObjectTracker(speech_cfg=speech_cfg, zone_cfg=zone_cfg)
    announcer = AnnouncementManager(config=speech_cfg)
    monitor = PerformanceMonitor(window_size=30)
    tts = SpeechWorker(enabled=not args.no_audio)

    esp32_status = None
    if args.source == "esp32":
        ip = args.ip
        if not ip and args.auto_ip:
            ip = discover_esp32_ip(args.mac)
            if not ip:
                raise RuntimeError(
                    f"Could not auto-discover ESP32-CAM MAC {args.mac} in ARP table. Pass --ip explicitly."
                )
            log.info("Auto-discovered ESP32-CAM IP: %s", ip)
        if not ip:
            raise ValueError("Provide --ip <IP> or --auto-ip when using --source esp32")
        reader = ESP32StreamReader(ip)
        esp32_status = reader.fetch_status()
        if esp32_status:
            log.info("ESP32-CAM /status: %s", esp32_status)
        source_label = f"ESP32({ip})"
    else:
        reader = WebcamReader(camera_index=args.camera_index)
        source_label = f"Webcam({args.camera_index})"

    reader.start()
    last_seq = 0
    current_lang = args.lang
    last_speech = "(waiting for confirmed objects)"
    saved_sample = False
    frames_processed = 0
    unique_labels_seen: Dict[str, int] = {}

    if not args.no_audio:
        tts.speak("BlindAssist is ready.")

    try:
        while True:
            if args.max_frames > 0 and frames_processed >= args.max_frames:
                break

            raw, new_seq = reader.buffer.get_latest(last_seq, timeout_s=5.0)
            if raw is None:
                log.warning("Waiting for frames from %s...", source_label)
                if args.max_frames > 0:
                    monitor.record_failure()
                    if monitor.failed_frames >= 3:
                        break
                continue
            last_seq = new_seq

            t_frame_start = time.perf_counter()
            rgb = cv2.cvtColor(raw.bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            decode_ms = (time.perf_counter() - t_frame_start) * 1000.0

            try:
                out = detector.detect_image(pil_img, decode_ms=decode_ms)
            except Exception as exc:
                log.error("Inference error: %s", exc)
                monitor.record_failure()
                continue

            tracks = tracker.update(out.detections)
            for tr in tracks:
                unique_labels_seen[tr.label] = unique_labels_seen.get(tr.label, 0) + 1

            now_s = time.monotonic()
            plan = announcer.plan(
                tracks=tracks,
                now_s=now_s,
                audio_busy=tts.is_busy,
                language=current_lang,
            )
            if plan.should_speak and plan.text:
                if tts.speak(plan.text):
                    announcer.mark_spoken(plan, now_s)
                    last_speech = plan.text

            e2e_ms = (time.perf_counter() - t_frame_start) * 1000.0
            monitor.record_success(
                FrameTiming(
                    capture_ms=round(raw.capture_ms, 2),
                    decode_ms=out.decode_ms,
                    preprocess_ms=out.preprocess_ms,
                    inference_ms=out.inference_ms,
                    postprocess_ms=out.postprocess_ms,
                    server_total_ms=out.server_total_ms,
                    end_to_end_ms=round(e2e_ms, 2),
                ),
                timestamp_s=now_s,
                detection_count=len(out.detections),
            )
            frames_processed += 1
            summary = monitor.summary()

            annotated = draw_overlay(
                frame=raw.bgr,
                tracks=tracks,
                zone_cfg=zone_cfg,
                summary=summary,
                last_speech=last_speech,
                language=current_lang,
                muted=tts.muted,
                source_label=source_label,
            )

            if args.save_sample and (not saved_sample or (tracks and frames_processed <= 10)):
                sample_path = Path(args.save_sample)
                sample_path.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(sample_path), annotated)
                saved_sample = True

            if frames_processed % 15 == 0:
                log.info(
                    "Frame %d | dets=%d tracks=%d | inf=%.1fms e2e=%.1fms | modelFPS=%.1f effFPS=%.1f | dropped=%d",
                    frames_processed,
                    len(out.detections),
                    len(tracks),
                    summary["avg_inference_ms"],
                    summary["avg_end_to_end_ms"],
                    summary["model_inference_fps"],
                    summary["effective_e2e_fps"],
                    reader.buffer.frames_dropped,
                )

            if not args.headless:
                cv2.imshow("BlindAssist Live", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    log.info("Quit requested via Q key.")
                    break
                elif key == ord("m"):
                    muted = tts.toggle_mute()
                    log.info("Audio %s", "MUTED" if muted else "UNMUTED")
                elif key == ord("l"):
                    current_lang = "ur-roman" if current_lang == "en" else "en"
                    announcer.reset()
                    log.info("Switched speech language to: %s", current_lang)
    except KeyboardInterrupt:
        log.info("Interrupted by user.")
    finally:
        reader.stop()
        tts.stop()
        if not args.headless:
            cv2.destroyAllWindows()

    report = {
        "source": source_label,
        "device_info": device_info,
        "esp32_status": esp32_status,
        "metrics": monitor.summary(),
        "stream_stats": {
            "frames_received": reader.buffer.frames_received,
            "frames_processed": frames_processed,
            "frames_dropped_by_latest_buffer": reader.buffer.frames_dropped,
            "reconnects": reader.reconnects,
            "decode_errors": reader.decode_errors,
        },
        "detections_seen": unique_labels_seen,
        "speech": {
            "backend": tts.backend,
            "language": current_lang,
            "utterances_spoken": tts.utterances_spoken,
            "tts_errors": tts.errors,
        },
    }

    if args.save_report:
        report_path = Path(args.save_report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        log.info("Saved telemetry report to %s", report_path)

    log.info("Session summary: %s", json.dumps(report["metrics"]))
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="BlindAssist live detection + audio pipeline")
    parser.add_argument("--source", choices=["esp32", "webcam"], default="esp32")
    parser.add_argument("--ip", default="", help="ESP32-CAM IP address (e.g. 192.168.0.105)")
    parser.add_argument("--auto-ip", action="store_true", help="Discover ESP32-CAM IP from ARP table")
    parser.add_argument("--mac", default=DEFAULT_ESP32_MAC, help="ESP32-CAM MAC for --auto-ip")
    parser.add_argument("--camera-index", type=int, default=0, help="OpenCV webcam index")
    parser.add_argument("--model", default="yolo11n.pt", help="YOLO weights path/name")
    parser.add_argument("--conf", type=float, default=0.45, help="Confidence threshold")
    parser.add_argument("--imgsz", type=int, default=320, help="YOLO input resolution")
    parser.add_argument("--lang", choices=["en", "ur-roman"], default="en", help="Speech language")
    parser.add_argument("--no-audio", action="store_true", help="Disable pyttsx3 speech output")
    parser.add_argument("--headless", action="store_true", help="Run without OpenCV GUI window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=unlimited)")
    parser.add_argument("--save-report", default="", help="Path to write JSON telemetry report")
    parser.add_argument("--save-sample", default="", help="Path to save an annotated sample frame")
    return parser


if __name__ == "__main__":
    run_pipeline(build_arg_parser().parse_args())
