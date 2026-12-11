"""Dual-Model Detector Combiner: Primary General YOLO + Pakistani / South Asian Street Specialist.

Combines BlindAssist's existing general indoor/outdoor detector (e.g., `yolov8s-worldv2.pt @ 320px`)
with an optional South Asian / Pakistani street specialist YOLO model (such as `iisc-aim/UVH-26`
`UVH-26-MV-YOLOv11-S.pt` [Apache-2.0] or a user fine-tuned Pakistani `best.pt`) without altering
any existing single-model behavior when disabled.

Key design guarantees:
- Canonicalizes South Asian / Pakistani road labels (Three-wheeler / autorickshaw / chingchi ->
  `rickshaw`, Two-wheeler -> `motorcycle`, Mini-bus -> `bus`, LCV/Van/Hatchback/Sedan/SUV -> `car`,
  rehri/handcart -> `cart`, speed_breaker -> `speed breaker`, manhole -> `manhole`).
- Ignores vague catch-all classes (`other`, `others`, `unknown`).
- Performs cross-model IoU deduplication so overlapping detections never produce duplicate boxes
  or double speech, preferring specific Pakistani classes (`rickshaw`) over generic `car`/`truck`.
- Supports CPU-friendly `specialist_every_n` cadence so live FPS remains fast on CPU-only laptops.
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

from config.settings import DetectionConfig
from detection.yolo_detector import Detection, InferenceOutput, YOLODetector

# Canonical label mapping from South Asian / Pakistani street datasets (UVH-26, IDD, Kaggle PK)
PAKISTAN_CANONICAL_LABELS: Dict[str, str] = {
    # Three-wheelers / Rickshaws / Chingchi / Qingqi
    "three-wheeler": "rickshaw",
    "three wheeler": "rickshaw",
    "3-wheeler": "rickshaw",
    "auto-rickshaw": "rickshaw",
    "autorickshaw": "rickshaw",
    "auto": "rickshaw",
    "rickshaw": "rickshaw",
    "chingchi": "rickshaw",
    "qingqi": "rickshaw",
    "qingqi-rickshaw": "rickshaw",
    "tuk-tuk": "rickshaw",
    # Two-wheelers / Motorbikes
    "two-wheeler": "motorcycle",
    "two wheeler": "motorcycle",
    "2-wheeler": "motorcycle",
    "motorbike": "motorcycle",
    "bike": "motorcycle",
    "scooter": "motorcycle",
    # Four-wheelers & local light commercial vehicles
    "four-wheeler": "car",
    "4-wheeler": "car",
    "hatchback": "car",
    "sedan": "car",
    "suv": "car",
    "muv": "car",
    "van": "car",
    "lcv": "car",
    "tempo-traveller": "car",
    "ltv": "car",
    "pickup": "car",
    # Heavy transport / public buses
    "mini-bus": "bus",
    "minibus": "bus",
    "coaster": "bus",
    "wagon": "bus",
    "htv": "truck",
    # Pedestrians & Pakistani street hazards (when custom fine-tuned)
    "pedestrian": "person",
    "pothole": "pothole",
    "speed_breaker": "speed breaker",
    "speed-breaker": "speed breaker",
    "speed bump": "speed breaker",
    "manhole": "manhole",
    "open_manhole": "manhole",
    "handcart": "cart",
    "rehri": "cart",
    "donkey_cart": "cart",
    "cart": "cart",
    "cow": "cow",
    "stray_dog": "dog",
    "dog": "dog",
    "bicycle": "bicycle",
    "bus": "bus",
    "truck": "truck",
    "car": "car",
    "motorcycle": "motorcycle",
    "person": "person",
    "footpath": "footpath",
    "curb": "curb",
    "stairs": "stairs",
}

IGNORED_SPECIALIST_LABELS = {"other", "others", "unknown", "misc"}

# Specific regional vehicle labels that override generic COCO `car`/`truck` when boxes overlap
SPECIFIC_OVERRIDE_CLASSES = {"rickshaw", "cart"}
VEHICLE_OVERLAP_GROUP = {"car", "truck", "bus", "rickshaw", "motorcycle", "bicycle", "cart"}


def canonicalize_specialist_label(raw_label: str) -> Optional[str]:
    """Normalize a specialist model class name into BlindAssist's canonical label space."""
    key = raw_label.strip().lower()
    if not key or key in IGNORED_SPECIALIST_LABELS:
        return None
    return PAKISTAN_CANONICAL_LABELS.get(key, key)


def box_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    """Compute IoU between two normalized (x1, y1, x2, y2) boxes."""
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def merge_dual_detections(
    primary_dets: List[Detection],
    specialist_dets: List[Detection],
    iou_threshold: float = 0.42,
) -> List[Detection]:
    """Merge primary general detections with canonicalized Pakistani street detections cleanly.

    Rules:
    - Canonicalizes specialist labels and skips `other`/`unknown`.
    - When a specialist `rickshaw`/`cart` overlaps a primary generic `car`/`truck` (IoU >= 0.40),
      replaces the generic box with the specific regional class so the user hears "riksha" once.
    - When both models detect the same class (or overlapping vehicle class) with IoU >= threshold,
      keeps the higher-confidence detection and avoids duplicate boxes.
    """
    merged: List[Detection] = list(primary_dets)

    for raw_s in specialist_dets:
        canon = canonicalize_specialist_label(raw_s.label)
        if canon is None:
            continue
        s_det = Detection(
            label=canon,
            confidence=raw_s.confidence,
            box_norm=raw_s.box_norm,
            cx=raw_s.cx,
            cy=raw_s.cy,
            area=raw_s.area,
        )

        matched_idx: Optional[int] = None
        best_iou = 0.0
        for idx, p_det in enumerate(merged):
            p_lbl = p_det.label.strip().lower()
            same_class = p_lbl == canon
            both_vehicles = (p_lbl in VEHICLE_OVERLAP_GROUP) and (canon in VEHICLE_OVERLAP_GROUP)
            if not (same_class or both_vehicles):
                continue
            ov = box_iou(p_det.box_norm, s_det.box_norm)
            if ov >= iou_threshold and ov > best_iou:
                best_iou = ov
                matched_idx = idx

        if matched_idx is None:
            merged.append(s_det)
        else:
            existing = merged[matched_idx]
            ex_lbl = existing.label.strip().lower()
            # Regional specialist classes (rickshaw/cart) win over generic car/truck on same object
            if canon in SPECIFIC_OVERRIDE_CLASSES and ex_lbl not in SPECIFIC_OVERRIDE_CLASSES:
                merged[matched_idx] = s_det
            elif s_det.confidence > existing.confidence and ex_lbl == canon:
                merged[matched_idx] = s_det

    merged.sort(key=lambda d: d.confidence, reverse=True)
    return merged


class CombinedYOLODetector:
    """Drop-in YOLODetector-compatible combiner for Primary + Pakistani Street Specialist models."""

    def __init__(
        self,
        primary: YOLODetector,
        specialist: YOLODetector,
        specialist_every_n: int = 2,
        merge_iou: float = 0.42,
    ) -> None:
        self.primary = primary
        self.specialist = specialist
        self.specialist_every_n = max(1, int(specialist_every_n))
        self.merge_iou = float(merge_iou)
        self._frame_counter: int = 0
        self._cached_specialist_dets: List[Detection] = []
        self._cached_specialist_at: float = 0.0
        self.device_info: Dict[str, Any] = {}

    @property
    def config(self) -> DetectionConfig:
        return self.primary.config

    @config.setter
    def config(self, cfg: DetectionConfig) -> None:
        self.primary.config = cfg
        # Keep specialist threshold slightly conservative to avoid false vehicle chatter indoors
        self.specialist.config = DetectionConfig(
            model_id=self.specialist.config.model_id,
            conf_threshold=max(0.32, cfg.conf_threshold + 0.06),
            iou_threshold=cfg.iou_threshold,
            imgsz=self.specialist.config.imgsz,
            max_det=cfg.max_det,
            min_box_area_ratio=cfg.min_box_area_ratio,
        )

    def load(self) -> Dict[str, Any]:
        p_info = self.primary.load()
        s_info = self.specialist.load()
        p_classes = set(p_info.get("active_classes_sample") or [])
        s_raw_names = getattr(self.specialist, "active_class_names", []) or []
        canon_specialist = sorted(
            {c for c in (canonicalize_specialist_label(x) for x in s_raw_names) if c}
        )
        self.device_info = {
            **p_info,
            "combined_mode": True,
            "specialist_model_id": self.specialist.config.model_id,
            "specialist_every_n": self.specialist_every_n,
            "specialist_classes_count": len(canon_specialist),
            "specialist_classes": canon_specialist,
            "active_classes_count": int(p_info.get("active_classes_count", 0)) + len(canon_specialist),
            "specialist_device": s_info.get("device", p_info.get("device", "cpu")),
        }
        return dict(self.device_info)

    def detect_image(self, image: Image.Image, decode_ms: float = 0.0) -> InferenceOutput:
        t0 = time.perf_counter()
        p_out = self.primary.detect_image(image, decode_ms=decode_ms)

        self._frame_counter += 1
        spec_inf_ms = 0.0
        now_m = time.monotonic()
        if self._frame_counter == 1 or (self._frame_counter % self.specialist_every_n) == 0:
            s_out = self.specialist.detect_image(image, decode_ms=0.0)
            self._cached_specialist_dets = s_out.detections
            self._cached_specialist_at = now_m
            spec_inf_ms = s_out.inference_ms
        elif (now_m - self._cached_specialist_at) > 0.65:
            # Never reuse stale specialist boxes across slow frames
            self._cached_specialist_dets = []

        merged = merge_dual_detections(
            primary_dets=p_out.detections,
            specialist_dets=self._cached_specialist_dets,
            iou_threshold=self.merge_iou,
        )
        total_ms = decode_ms + (time.perf_counter() - t0) * 1000.0
        return InferenceOutput(
            detections=merged,
            image_size=p_out.image_size,
            device_used=p_out.device_used,
            decode_ms=p_out.decode_ms,
            preprocess_ms=p_out.preprocess_ms,
            inference_ms=round(p_out.inference_ms + spec_inf_ms, 2),
            postprocess_ms=p_out.postprocess_ms,
            server_total_ms=round(total_ms, 2),
        )
