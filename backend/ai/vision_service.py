"""Cloud AI vision service reusing BlindAssist's existing enhancer, YOLO, tracker, and SceneGraph.

Maintains isolated per-device temporal state (`ObjectTracker` + `TemporalSceneGraph` +
`SceneGraphPlanner`) so multiple ESP32-CAM smart glasses never contaminate each other's tracks.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from camera.image_enhancer import enhance_esp32_frame
from config.settings import DetectionConfig, SpeechConfig, ZoneConfig
from detection.combined_detector import CombinedYOLODetector
from detection.onnx_yolo_detector import ONNXYOLODetector
from detection.object_tracker import ObjectTracker
from detection.yolo_detector import Detection, InferenceOutput, YOLODetector
from intelligence.navigation_planner import NavigationAlert
from intelligence.scene_graph import SceneGraphPlanner, TemporalSceneGraph

log = logging.getLogger("BlindAssistCloudVision")


@dataclass
class VisionResult:
    alert: NavigationAlert
    detections_count: int
    raw_luma: float
    ai_ms: float
    detections_summary: List[Dict[str, Any]]
    annotated_jpeg: Optional[bytes] = None
    detections: Optional[List[Detection]] = None


class _MockDetector:
    """Deterministic lightweight detector used strictly in automated E2E/failure tests."""

    def __init__(self) -> None:
        self.config = DetectionConfig(model_id="mock-detector", imgsz=320)
        self.device_info = {"device": "cpu", "runtime": "mock", "active_classes_count": 80}
        self.forced_detections: Optional[List[Detection]] = None

    def load(self) -> Dict[str, Any]:
        return dict(self.device_info)

    def detect_image(self, image: Image.Image, decode_ms: float = 0.0) -> InferenceOutput:
        dets = (
            list(self.forced_detections)
            if self.forced_detections is not None
            else [
                Detection(
                    label="person",
                    confidence=0.91,
                    box_norm=(0.30, 0.12, 0.70, 0.92),
                    cx=0.50,
                    cy=0.52,
                    area=0.32,
                )
            ]
        )
        return InferenceOutput(
            detections=dets,
            image_size=image.size,
            device_used="mock",
            decode_ms=decode_ms,
            preprocess_ms=1.0,
            inference_ms=2.0,
            postprocess_ms=0.5,
            server_total_ms=3.5,
        )


class _DevicePipelineState:
    def __init__(
        self,
        conf_threshold: float,
        direction_calibrated: bool,
        calibrated_steps: bool,
        min_hits: int = 1,
    ) -> None:
        # Cloud snapshot uploads run at ~0.5–1.5 FPS, so min_track_hits=1 enables instant
        # response on single captures while cooldowns + risk scores prevent spam.
        self.direction_calibrated = direction_calibrated
        self.speech_cfg = SpeechConfig(
            language="ur",
            same_scene_cooldown_s=6.0,
            min_utterance_gap_s=1.8,
            max_objects_per_utterance=3,
            require_confirmed_tracks=(min_hits > 1),
            min_track_hits=min_hits,
            max_missed_frames=4,
        )
        self.zone_cfg = ZoneConfig()
        self.tracker = ObjectTracker(speech_cfg=self.speech_cfg, zone_cfg=self.zone_cfg)
        self.scene_graph = TemporalSceneGraph()
        self.planner = SceneGraphPlanner(
            scene_graph=self.scene_graph,
            min_confirmed_hits=min_hits,
            conf_floor=max(0.24, conf_threshold + 0.04),
            uncertain_conf_floor=max(0.20, conf_threshold),
            same_track_cooldown_s=6.0,
            calibrated_steps=calibrated_steps,
            ego_motion_uncertain=True,
            emit_path_cleared=False,
        )


class CloudVisionService:
    """Thread-safe cloud wrapper over BlindAssist's existing AI detection & navigation pipeline."""

    def __init__(
        self,
        runtime: str = "auto",
        model_id: str = "yolov8s-worldv2.pt",
        specialist_model: str = "",
        imgsz: int = 320,
        conf_threshold: float = 0.24,
        direction_calibrated: bool = False,
        calibrated_steps: bool = False,
        min_confirmed_hits: int = 1,
    ) -> None:
        self.runtime = runtime
        self.model_id = model_id
        self.specialist_model = specialist_model.strip()
        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.direction_calibrated = direction_calibrated
        self.calibrated_steps = calibrated_steps
        self.min_confirmed_hits = max(1, int(min_confirmed_hits))

        self._lock = threading.Lock()
        self._detector: Any = None
        self._device_states: Dict[str, _DevicePipelineState] = {}
        self.device_info: Dict[str, Any] = {}
        self.fail_next_ai = False  # Test hook for fault injection

    def load(self) -> Dict[str, Any]:
        if self.runtime == "mock":
            self._detector = _MockDetector()
            self.device_info = self._detector.load()
            return dict(self.device_info)

        use_onnx = (
            self.runtime == "onnx"
            or str(self.model_id).lower().endswith(".onnx")
        )
        detector_cls = ONNXYOLODetector if use_onnx else YOLODetector

        # Keep half of CPU cores free for smooth 15 FPS MJPEG streaming, WebSockets, and Piper TTS
        if not use_onnx:
            try:
                import torch

                cpu_n = os.cpu_count() or 4
                torch.set_num_threads(max(2, cpu_n // 2))
            except Exception:
                pass

        primary = detector_cls(
            config=DetectionConfig(
                model_id=self.model_id,
                conf_threshold=self.conf_threshold,
                imgsz=self.imgsz,
                max_det=25,
                min_box_area_ratio=0.0008,
            )
        )
        if self.specialist_model:
            spec_cls = ONNXYOLODetector if (use_onnx or self.specialist_model.lower().endswith(".onnx")) else YOLODetector
            spec = spec_cls(
                config=DetectionConfig(
                    model_id=self.specialist_model,
                    conf_threshold=max(0.48, self.conf_threshold + 0.20),
                    imgsz=self.imgsz,
                    max_det=25,
                    min_box_area_ratio=0.0008,
                )
            )
            self._detector = CombinedYOLODetector(primary=primary, specialist=spec, specialist_every_n=3)
        else:
            self._detector = primary

        self.device_info = self._detector.load()
        # Warm up detector on a tiny dummy image so first real frame has no cold-start spike
        try:
            dummy = Image.fromarray(np.zeros((240, 320, 3), dtype=np.uint8))
            self._detector.detect_image(dummy)
        except Exception as exc:
            log.debug("Warmup skipped: %s", exc)
        log.info("CloudVisionService loaded detector: %s", self.device_info)
        return dict(self.device_info)

    def switch_model(
        self,
        model_id: str,
        imgsz: int = 480,
        conf_threshold: float = 0.26,
        use_specialist: bool = True,
    ) -> Dict[str, Any]:
        """Hot-swap the primary YOLO model / resolution safely at runtime."""
        with self._lock:
            self.model_id = model_id
            self.imgsz = max(256, min(640, int(imgsz)))
            self.conf_threshold = max(0.15, min(0.75, float(conf_threshold)))
            if not use_specialist:
                self._saved_specialist = getattr(self, "_saved_specialist", self.specialist_model)
                self.specialist_model = ""
            elif not self.specialist_model and getattr(self, "_saved_specialist", ""):
                self.specialist_model = self._saved_specialist
            self._device_states.clear()
            return self.load()

    def _get_state(self, device_id: str) -> _DevicePipelineState:
        st = self._device_states.get(device_id)
        if st is None:
            st = _DevicePipelineState(
                conf_threshold=self.conf_threshold,
                direction_calibrated=self.direction_calibrated,
                calibrated_steps=self.calibrated_steps,
                min_hits=self.min_confirmed_hits,
            )
            self._device_states[device_id] = st
        return st

    def analyze_bgr(
        self,
        device_id: str,
        bgr: np.ndarray,
        enhance: bool = True,
        force_announce: bool = False,
        render_jpeg: bool = True,
    ) -> VisionResult:
        """Analyze an already-decoded BGR frame (used by decoupled 15 FPS MJPEG bridge)."""
        if self.fail_next_ai:
            self.fail_next_ai = False
            raise RuntimeError("Simulated cloud AI analysis failure")
        if bgr is None or bgr.size == 0:
            raise ValueError("Empty BGR frame")

        t0 = time.perf_counter()
        raw_luma = float(cv2.mean(bgr[::8, ::8])[0])
        proc = enhance_esp32_frame(bgr) if enhance else bgr
        pil_img = Image.fromarray(cv2.cvtColor(proc, cv2.COLOR_BGR2RGB))

        with self._lock:
            if self._detector is None:
                self.load()
            out = self._detector.detect_image(pil_img)
            state = self._get_state(device_id)
            if force_announce:
                state.planner.reset()
            now_s = time.monotonic()
            state.tracker.update(out.detections, now_s=now_s)
            recent = state.tracker.recent_tracks(max_missed=2)
            snap = state.scene_graph.update(
                recent,
                now_s=now_s,
                direction_calibrated=state.direction_calibrated,
            )
            alert = state.planner.evaluate(
                snap,
                now_s=now_s,
                frame_valid_for_clear=(raw_luma >= 18.0),
                defer_commit=False,
            )

        ai_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        summary = [
            {
                "label": d.label,
                "confidence": round(d.confidence, 2),
                "box_norm": [round(x, 3) for x in d.box_norm],
            }
            for d in out.detections[:10]
        ]
        annotated_jpeg = (
            self.draw_overlay_jpeg(proc, out.detections, alert.roman_urdu, ai_ms)
            if render_jpeg
            else None
        )
        return VisionResult(
            alert=alert,
            detections_count=len(out.detections),
            raw_luma=round(raw_luma, 1),
            ai_ms=ai_ms,
            detections_summary=summary,
            annotated_jpeg=annotated_jpeg,
            detections=list(out.detections),
        )

    def analyze_image_bytes(
        self,
        device_id: str,
        image_bytes: bytes,
        enhance: bool = True,
        force_announce: bool = False,
    ) -> VisionResult:
        """Decode image -> existing v6 Crisp enhancer -> YOLO -> SceneGraphPlanner -> Urdu alert."""
        if self.fail_next_ai:
            self.fail_next_ai = False
            raise RuntimeError("Simulated cloud AI analysis failure")

        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Corrupt or unreadable image bytes")
        return self.analyze_bgr(device_id, bgr, enhance=enhance, force_announce=force_announce, render_jpeg=True)

    @staticmethod
    def draw_overlay_jpeg(
        bgr: np.ndarray,
        detections: List[Detection],
        alert_text: str = "",
        ai_ms: float = 0.0,
        vid_fps: float = 0.0,
        ai_fps: float = 0.0,
        source_label: str = "",
        jpeg_quality: int = 78,
    ) -> Optional[bytes]:
        try:
            vis = bgr.copy()
            h, w = vis.shape[:2]
            # Draw subtle center corridor guides (matches BlindAssist ZoneConfig 0.30..0.70)
            cv2.line(vis, (int(w * 0.30), 0), (int(w * 0.30), h), (70, 95, 130), 1)
            cv2.line(vis, (int(w * 0.70), 0), (int(w * 0.70), h), (70, 95, 130), 1)

            for d in detections[:15]:
                x1, y1, x2, y2 = d.box_norm
                px1, py1 = max(0, int(x1 * w)), max(0, int(y1 * h))
                px2, py2 = min(w - 1, int(x2 * w)), min(h - 1, int(y2 * h))
                in_center = not (x2 < 0.30 or x1 > 0.70)
                color = (60, 80, 255) if (in_center and d.area >= 0.14) else ((40, 200, 255) if in_center else (80, 230, 110))
                cv2.rectangle(vis, (px1, py1), (px2, py2), color, 2)
                tag = f"{d.label} {int(d.confidence * 100)}%"
                (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
                ty = max(th + 6, py1)
                cv2.rectangle(vis, (px1, ty - th - 6), (px1 + tw + 8, ty), color, -1)
                cv2.putText(vis, tag, (px1 + 4, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (10, 15, 25), 1, cv2.LINE_AA)

            # Bottom HUD bar (never collides with top-left HTML badge)
            parts = []
            if source_label:
                parts.append(source_label)
            if vid_fps > 0:
                parts.append(f"Vid {vid_fps:.1f} FPS")
            if ai_fps > 0:
                parts.append(f"AI {ai_fps:.1f} FPS ({ai_ms:.0f}ms)")
            else:
                parts.append(f"AI {ai_ms:.0f}ms")
            parts.append(f"Obj {len(detections)}")
            bar = " | ".join(parts)
            cv2.rectangle(vis, (0, h - 26), (w, h), (12, 18, 32), -1)
            cv2.putText(vis, bar[:78], (8, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (134, 239, 172), 1, cv2.LINE_AA)

            if alert_text:
                cv2.rectangle(vis, (0, h - 52), (w, h - 26), (20, 40, 28), -1)
                cv2.putText(vis, alert_text[:68], (8, h - 34), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (240, 253, 244), 1, cv2.LINE_AA)

            ok, enc = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
            return enc.tobytes() if ok else None
        except Exception:
            return None
