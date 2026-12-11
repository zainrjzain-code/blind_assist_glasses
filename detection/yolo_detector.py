"""YOLO object detection wrapper with device verification and stage timing."""

from __future__ import annotations

import base64
import binascii
import io
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, UnidentifiedImageError

from config.settings import DetectionConfig


@dataclass
class Detection:
    """Normalized object detection result."""

    label: str
    confidence: float
    box_norm: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in [0, 1]
    cx: float
    cy: float
    area: float


@dataclass
class InferenceOutput:
    """Detection output accompanied by server-side timing breakdown."""

    detections: List[Detection]
    image_size: Tuple[int, int]
    device_used: str
    decode_ms: float
    preprocess_ms: float
    inference_ms: float
    postprocess_ms: float
    server_total_ms: float


def decode_base64_image(
    image_b64: str,
    max_width: int = 640,
) -> Tuple[Image.Image, float]:
    """Decode a base64 image (or data URL) into an RGB PIL Image and measure decode time."""
    if not image_b64 or not isinstance(image_b64, str):
        raise ValueError("Empty or invalid image payload")

    t0 = time.perf_counter()
    raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
    raw_b64 = raw_b64.strip()
    if not raw_b64:
        raise ValueError("Empty base64 image content")

    try:
        image_bytes = base64.b64decode(raw_b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError(f"Malformed base64 image data: {exc}") from exc

    try:
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Unable to decode image bytes: {exc}") from exc

    if max_width > 0 and img.width > max_width:
        new_height = max(1, round(img.height * (max_width / img.width)))
        img = img.resize((max_width, new_height), Image.Resampling.BILINEAR)

    decode_ms = (time.perf_counter() - t0) * 1000.0
    return img, decode_ms


def verify_torch_device() -> Dict[str, Any]:
    """Inspect PyTorch runtime device and GPU details without assuming availability."""
    import torch  # Imported lazily so pure-logic tests run without torch

    cuda_available = bool(torch.cuda.is_available())
    device = "cuda:0" if cuda_available else "cpu"
    gpu_name = torch.cuda.get_device_name(0) if cuda_available else None
    return {
        "torch_version": torch.__version__,
        "cuda_available": cuda_available,
        "device": device,
        "gpu_name": gpu_name,
    }


# Classes that frequently cause false-positive hallucinations on low-light OV2640 walls/fans
# require much higher confidence so real assistive objects can use a sensitive threshold.
STRICT_CONF_CLASSES = {
    "toilet": 0.68,
    "scissors": 0.65,
    "airplane": 0.72,
    "boat": 0.70,
    "surfboard": 0.72,
    "skis": 0.72,
    "snowboard": 0.72,
    "kite": 0.70,
    "skateboard": 0.65,
    "fire hydrant": 0.70,
    "parking meter": 0.70,
    "giraffe": 0.75,
    "zebra": 0.75,
    "elephant": 0.75,
    "bear": 0.75,
    "sheep": 0.72,
    "cow": 0.70,
    "horse": 0.70,
    "toothbrush": 0.65,
    "hair drier": 0.65,
    "tie": 0.65,
    "clock": 0.55,
}


class YOLODetector:
    """Thread-safe wrapper around Ultralytics YOLO for Phase 1 inference."""

    def __init__(
        self,
        config: Optional[DetectionConfig] = None,
        model: Optional[Any] = None,
        device: Optional[str] = None,
    ) -> None:
        self.config = config or DetectionConfig()
        self._model = model
        self._device = device
        self.device_info: Dict[str, Any] = {}

    def load(self) -> Dict[str, Any]:
        """Load YOLO weights (.pt or .onnx), apply explicit vocabulary if set, and warm up."""
        if self._model is None:
            from ultralytics import YOLO

            is_onnx = str(self.config.model_id).lower().endswith(".onnx")
            self.device_info = verify_torch_device()
            self._device = self._device or ("cpu" if is_onnx else self.device_info["device"])
            if is_onnx:
                self._model = YOLO(self.config.model_id, task="detect")
                self.device_info["runtime"] = "onnxruntime"
            else:
                self._model = YOLO(self.config.model_id)
                self._model.to(self._device)
                self.device_info["runtime"] = "pytorch"
        else:
            self._device = self._device or "cpu"
            self.device_info = {"device": self._device, "cuda_available": self._device.startswith("cuda")}

        # Explicit YOLO-World custom vocabulary handling (never silently ignored!)
        if self.config.vocabulary:
            if not hasattr(self._model, "set_classes"):
                raise RuntimeError(
                    f"Custom vocabulary requires a YOLO-World model supporting set_classes() "
                    f"(got {self.config.model_id})"
                )
            self._model.set_classes(list(self.config.vocabulary))

        raw_names = getattr(self._model, "names", {}) or {}
        if isinstance(raw_names, dict):
            self.active_class_names = [str(raw_names[k]) for k in sorted(raw_names.keys())]
        else:
            self.active_class_names = [str(x) for x in raw_names]
        self.device_info["model_id"] = self.config.model_id
        self.device_info["active_classes_count"] = len(self.active_class_names)
        self.device_info["custom_vocabulary_active"] = bool(self.config.vocabulary)
        self.device_info["sample_classes"] = self.active_class_names[:12]

        self._warmup()
        return self.device_info

    def _warmup(self) -> None:
        """Warm up model kernels to eliminate first-frame latency spikes."""
        dummy = Image.new("RGB", (self.config.imgsz, self.config.imgsz))
        self._predict_raw(dummy)

    def _predict_raw(self, image: Image.Image) -> Any:
        """Invoke Ultralytics predict without deprecated kwargs."""
        if self._model is None:
            raise RuntimeError("YOLODetector must be loaded before calling predict")

        kwargs: Dict[str, Any] = {
            "source": image,
            "conf": self.config.conf_threshold,
            "iou": self.config.iou_threshold,
            "imgsz": self.config.imgsz,
            "max_det": self.config.max_det,
            "verbose": False,
        }
        if self._device is not None:
            kwargs["device"] = self._device

        results = self._model.predict(**kwargs)
        if not results:
            raise RuntimeError("YOLO model returned empty results list")
        return results[0]

    def detect_image(self, image: Image.Image, decode_ms: float = 0.0) -> InferenceOutput:
        """Run detection on a decoded PIL image and return normalized detections + timings."""
        t_start = time.perf_counter()
        result = self._predict_raw(image)

        speed = getattr(result, "speed", None) or {}
        preprocess_ms = float(speed.get("preprocess", 0.0))
        inference_ms = float(speed.get("inference", 0.0))
        postprocess_ms = float(speed.get("postprocess", 0.0))

        detections: List[Detection] = []
        names = getattr(result, "names", {})
        boxes = getattr(result, "boxes", []) or []

        for box in boxes:
            x1, y1, x2, y2 = [min(1.0, max(0.0, float(v))) for v in box.xyxyn[0].tolist()]
            w = max(0.0, x2 - x1)
            h = max(0.0, y2 - y1)
            area = w * h
            if area < self.config.min_box_area_ratio:
                continue

            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            label = str(names.get(cls_id, cls_id)) if isinstance(names, dict) else str(names[cls_id])

            min_cls_conf = STRICT_CONF_CLASSES.get(label.lower(), self.config.conf_threshold)
            if conf < min_cls_conf:
                continue

            detections.append(
                Detection(
                    label=label,
                    confidence=round(conf, 3),
                    box_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
                    cx=(x1 + x2) / 2.0,
                    cy=(y1 + y2) / 2.0,
                    area=area,
                )
            )

        infer_wall_ms = (time.perf_counter() - t_start) * 1000.0
        if inference_ms <= 0.0:
            inference_ms = infer_wall_ms

        actual_device = str(getattr(self._model, "device", self._device or "unknown"))
        server_total_ms = decode_ms + infer_wall_ms

        return InferenceOutput(
            detections=detections,
            image_size=image.size,
            device_used=actual_device,
            decode_ms=round(decode_ms, 2),
            preprocess_ms=round(preprocess_ms, 2),
            inference_ms=round(inference_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            server_total_ms=round(server_total_ms, 2),
        )

    def detect_base64(self, image_b64: str) -> InferenceOutput:
        """Decode base64 frame and run YOLO detection."""
        image, decode_ms = decode_base64_image(image_b64, max_width=self.config.max_frame_width)
        return self.detect_image(image, decode_ms=decode_ms)
