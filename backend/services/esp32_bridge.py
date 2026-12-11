"""Decoupled Smooth MJPEG + Parallel AI Bridge for local ESP32-CAM streams.

Reuses BlindAssist's existing `ESP32StreamReader` (`http://<ip>/stream`),
`discover_esp32_ip` (ARP MAC auto-discovery), and `enhance_esp32_frame` (v6.1 Low-Light Crisp).

Architecture (zero video stutter):
  Thread 1 (Fast Video, 12-16 FPS):
      ESP32 /stream -> enhance_esp32_frame -> overlay latest AI boxes -> publish MJPEG frame
  Thread 2 (Parallel AI, 3-5 FPS, latest-frame-only):
      newest raw BGR -> CloudVisionService.analyze_bgr -> update shared boxes + trigger Urdu TTS callback
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import socket
import threading
import time
import urllib.request
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from backend.ai.vision_service import CloudVisionService, VisionResult
from camera.esp32_stream_receiver import ESP32StreamReader, discover_esp32_ip
from camera.image_enhancer import enhance_esp32_frame
from detection.yolo_detector import Detection

log = logging.getLogger("BlindAssistESP32Bridge")


class SessionFrameStream:
    """Thread-safe latest-frame broadcaster for smooth MJPEG streaming (`/api/session/stream`)."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._jpeg: Optional[bytes] = None
        self._seq: int = 0
        self._ts: float = 0.0
        self._source: str = ""
        self._meta: Dict[str, Any] = {}

    def publish(self, jpeg: bytes, source: str = "", meta: Optional[Dict[str, Any]] = None) -> None:
        with self._cond:
            self._jpeg = jpeg
            self._seq += 1
            self._ts = time.time()
            self._source = source
            self._meta = dict(meta or {})
            self._cond.notify_all()

    def get_latest(self) -> Tuple[Optional[bytes], int, Dict[str, Any]]:
        with self._cond:
            return self._jpeg, self._seq, dict(self._meta)

    def wait_next(self, last_seq: int, timeout_s: float = 1.5) -> Tuple[Optional[bytes], int]:
        with self._cond:
            deadline = time.monotonic() + timeout_s
            while self._seq == last_seq:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return self._jpeg, self._seq
                self._cond.wait(timeout=rem)
            return self._jpeg, self._seq


class DecoupledESP32Bridge:
    """Connects an ESP32-CAM MJPEG stream to BlindAssist Cloud AI + smooth MJPEG + Urdu audio."""

    def __init__(
        self,
        esp32_ip: str,
        session_id: str,
        vision: CloudVisionService,
        frame_stream: SessionFrameStream,
        on_alert: Callable[[VisionResult, str], None],
        on_status: Callable[[bool, Optional[int], Dict[str, Any]], None],
    ) -> None:
        self.esp32_ip = esp32_ip
        self.session_id = session_id
        self.device_id = f"esp32-{esp32_ip.replace('.', '-')}"
        self.vision = vision
        self.frame_stream = frame_stream
        self.on_alert = on_alert
        self.on_status = on_status

        self._reader = ESP32StreamReader(esp32_ip=esp32_ip, timeout_s=6.0, reconnect_delay_s=1.5)
        self._stop = threading.Event()
        self._vid_thread: Optional[threading.Thread] = None
        self._ai_thread: Optional[threading.Thread] = None

        # Shared state between fast video thread and parallel AI thread
        self._ai_cond = threading.Condition()
        self._pending_bgr: Optional[np.ndarray] = None
        self._pending_seq: int = 0

        self._overlay_lock = threading.Lock()
        self._detections: List[Detection] = []
        self._alert_text: str = ""
        self._alert_ts: float = 0.0
        self._ai_ms: float = 0.0
        self._ai_fps: float = 0.0
        self._vid_fps: float = 0.0
        self._rssi_dbm: Optional[int] = None

    def start(self) -> Dict[str, Any]:
        status = self._reader.fetch_status()
        if isinstance(status, dict):
            self._rssi_dbm = status.get("rssi_dbm")
        self._stop.clear()
        self._reader.start()
        self._vid_thread = threading.Thread(
            target=self._video_loop, name=f"esp32-vid-{self.session_id}", daemon=True
        )
        self._ai_thread = threading.Thread(
            target=self._ai_loop, name=f"esp32-ai-{self.session_id}", daemon=True
        )
        self._vid_thread.start()
        self._ai_thread.start()
        return status or {"ip": self.esp32_ip}

    def stop(self) -> None:
        self._stop.set()
        self._reader.stop()
        with self._ai_cond:
            self._ai_cond.notify_all()
        if self._vid_thread and self._vid_thread.is_alive():
            self._vid_thread.join(timeout=1.5)
        if self._ai_thread and self._ai_thread.is_alive():
            self._ai_thread.join(timeout=1.5)

    def _video_loop(self) -> None:
        seq = 0
        vid_times: deque[float] = deque(maxlen=25)
        last_status_push = 0.0
        online_now = False

        while not self._stop.is_set():
            frame, seq = self._reader.buffer.get_latest(seq, timeout_s=2.0)
            now = time.monotonic()
            if frame is None:
                if online_now:
                    online_now = False
                    self.on_status(False, self._rssi_dbm, {"vid_fps": 0.0, "ai_fps": 0.0})
                continue

            online_now = True
            vid_times.append(now)
            vid_fps = 0.0
            if len(vid_times) >= 2:
                span = vid_times[-1] - vid_times[0]
                if span > 0:
                    vid_fps = (len(vid_times) - 1) / span

            # Fast v6.1 Low-Light Crisp enhancement ONCE (~12-18ms), reused by both video and AI
            enhanced = enhance_esp32_frame(frame.bgr)

            # Hand newest already-enhanced BGR to parallel AI worker (non-blocking, drops stale frames)
            with self._ai_cond:
                self._pending_bgr = enhanced
                self._pending_seq += 1
                self._ai_cond.notify()

            with self._overlay_lock:
                self._vid_fps = vid_fps
                dets = list(self._detections)
                alert_txt = self._alert_text if (now - self._alert_ts) < 5.0 else ""
                ai_ms = self._ai_ms
                ai_fps = self._ai_fps

            jpeg = self.vision.draw_overlay_jpeg(
                enhanced,
                dets,
                alert_text=alert_txt,
                ai_ms=ai_ms,
                vid_fps=vid_fps,
                ai_fps=ai_fps,
                source_label=f"ESP32 ({self.esp32_ip})",
                jpeg_quality=76,
            )
            if jpeg:
                self.frame_stream.publish(
                    jpeg,
                    source=f"ESP32 ({self.esp32_ip})",
                    meta={
                        "vid_fps": round(vid_fps, 1),
                        "ai_fps": round(ai_fps, 1),
                        "ai_ms": round(ai_ms, 1),
                        "detections_count": len(dets),
                    },
                )

            if (now - last_status_push) >= 2.5:
                last_status_push = now
                self.on_status(
                    True,
                    self._rssi_dbm,
                    {
                        "vid_fps": round(vid_fps, 1),
                        "ai_fps": round(ai_fps, 1),
                        "ai_ms": round(ai_ms, 1),
                        "detections_count": len(dets),
                    },
                )

    def _ai_loop(self) -> None:
        last_seq = 0
        ai_times: deque[float] = deque(maxlen=15)

        while not self._stop.is_set():
            with self._ai_cond:
                while self._pending_seq == last_seq and not self._stop.is_set():
                    self._ai_cond.wait(timeout=1.0)
                if self._stop.is_set():
                    break
                bgr = self._pending_bgr
                last_seq = self._pending_seq

            if bgr is None:
                continue

            try:
                v_res = self.vision.analyze_bgr(
                    self.device_id,
                    bgr,
                    enhance=False,
                    force_announce=False,
                    render_jpeg=False,
                )
            except Exception as exc:
                log.debug("ESP32 bridge AI skipped frame: %s", exc)
                continue
            time.sleep(0.05)

            now = time.monotonic()
            ai_times.append(now)
            ai_fps = 0.0
            if len(ai_times) >= 2:
                span = ai_times[-1] - ai_times[0]
                if span > 0:
                    ai_fps = (len(ai_times) - 1) / span

            with self._overlay_lock:
                self._detections = list(v_res.detections or [])
                self._ai_ms = v_res.ai_ms
                self._ai_fps = ai_fps
                if v_res.alert.should_speak and v_res.alert.roman_urdu:
                    self._alert_text = v_res.alert.roman_urdu
                    self._alert_ts = now

            if v_res.alert.should_speak and (v_res.alert.urdu_tts or v_res.alert.roman_urdu):
                try:
                    self.on_alert(v_res, self.device_id)
                except Exception as exc:
                    log.error("ESP32 bridge alert callback error: %s", exc)


def _get_active_lan_prefix() -> Optional[str]:
    """Detect the laptop's current active Wi-Fi/LAN /24 subnet prefix (works on ANY Wi-Fi)."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(("8.8.8.8", 80))
            local_ip = s.getsockname()[0]
        finally:
            s.close()
        parts = local_ip.split(".")
        if len(parts) == 4 and not local_ip.startswith("127."):
            return ".".join(parts[:3])
    except Exception:
        pass
    return None


def _probe_esp32_status(ip: str) -> Optional[str]:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(0.35)
    try:
        if s.connect_ex((ip, 80)) != 0:
            return None
    except Exception:
        return None
    finally:
        s.close()
    try:
        with urllib.request.urlopen(f"http://{ip}/status", timeout=1.0) as resp:
            data = json.loads(resp.read().decode("utf-8", "ignore"))
            if isinstance(data, dict) and data.get("status") == "ok" and "resolution" in data:
                return ip
    except Exception:
        pass
    return None


def discover_esp32_universal(active_scan: bool = True) -> Optional[str]:
    """Discover ESP32-CAM on ANY Wi-Fi network via verified `/status` check (mDNS -> ARP -> subnet)."""
    # 1. Fast mDNS lookup (`blindassist-esp32cam.local`) — MUST pass /status verification!
    try:
        mdns_ip = socket.gethostbyname("blindassist-esp32cam.local")
        if mdns_ip and not mdns_ip.startswith("127.") and _probe_esp32_status(mdns_ip):
            return mdns_ip
    except Exception:
        pass

    # 2. Instant ARP table lookup by ESP32 MAC — MUST pass /status verification!
    found = discover_esp32_ip()
    if found and _probe_esp32_status(found):
        return found

    if not active_scan:
        return None

    # 3. Active parallel /24 scan on whatever Wi-Fi subnet this device is currently connected to
    prefix = _get_active_lan_prefix()
    if not prefix:
        return None
    candidates = [f"{prefix}.{i}" for i in range(2, 254)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=64) as ex:
        for hit in ex.map(_probe_esp32_status, candidates):
            if hit:
                return hit
    return None


def resolve_esp32_ip(esp32_ip: str, active_scan: bool = True) -> str:
    """Resolve explicit LAN IP or `'auto'` via universal mDNS + ARP + subnet discovery."""
    cleaned = (esp32_ip or "").strip()
    if not cleaned or cleaned.lower() == "auto":
        found = discover_esp32_universal(active_scan=active_scan)
        if not found:
            raise ValueError(
                "ESP32-CAM not found on current Wi-Fi. Make sure ESP32-CAM is powered on and connected to the same Wi-Fi (or set Cloud URL in http://192.168.4.1)."
            )
        return found
    return cleaned
