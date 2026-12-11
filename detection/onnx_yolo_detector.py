"""Lightweight Zero-PyTorch ONNX Runtime YOLO11/YOLO8 Detector for 512MB Free Cloud Hosting.

Runs BlindAssist's exported YOLO11s (`models/onnx/yolo11s_480.onnx`) and Pakistani UVH-26
(`models/onnx/uvh26_480.onnx`) models using ONLY `onnxruntime` + `numpy` + `opencv-python-headless`
— no `torch`, no `torchvision`, no `ultralytics` — keeping total cloud RAM comfortably under
~280–340 MB (fits inside Render Free's 512 MB RAM limit with zero OOM crashes).
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config.settings import DetectionConfig
from detection.yolo_detector import Detection, InferenceOutput, STRICT_CONF_CLASSES

COCO_80_NAMES: Dict[int, str] = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 4: "airplane",
    5: "bus", 6: "train", 7: "truck", 8: "boat", 9: "traffic light",
    10: "fire hydrant", 11: "stop sign", 12: "parking meter", 13: "bench",
    14: "bird", 15: "cat", 16: "dog", 17: "horse", 18: "sheep", 19: "cow",
    20: "elephant", 21: "bear", 22: "zebra", 23: "giraffe", 24: "backpack",
    25: "umbrella", 26: "handbag", 27: "tie", 28: "suitcase", 29: "frisbee",
    30: "skis", 31: "snowboard", 32: "sports ball", 33: "kite", 34: "baseball bat",
    35: "baseball glove", 36: "skateboard", 37: "surfboard", 38: "tennis racket",
    39: "bottle", 40: "wine glass", 41: "cup", 42: "fork", 43: "knife",
    44: "spoon", 45: "bowl", 46: "banana", 47: "apple", 48: "sandwich",
    49: "orange", 50: "broccoli", 51: "carrot", 52: "hot dog", 53: "pizza",
    54: "donut", 55: "cake", 56: "chair", 57: "couch", 58: "potted plant",
    59: "bed", 60: "dining table", 61: "toilet", 62: "tv", 63: "laptop",
    64: "mouse", 65: "remote", 66: "keyboard", 67: "cell phone", 68: "microwave",
    69: "oven", 70: "toaster", 71: "sink", 72: "refrigerator", 73: "book",
    74: "clock", 75: "vase", 76: "scissors", 77: "teddy bear", 78: "hair drier",
    79: "toothbrush",
}

UVH26_NAMES: Dict[int, str] = {
    0: "Hatchback", 1: "Sedan", 2: "SUV", 3: "MUV", 4: "Bus",
    5: "Truck", 6: "Three-wheeler", 7: "Two-wheeler", 8: "LCV",
    9: "Mini-bus", 10: "tempo-traveller", 11: "bicycle", 12: "Van", 13: "Others",
}


class ONNXYOLODetector:
    """Drop-in low-RAM replacement for `YOLODetector` powered strictly by `onnxruntime`."""

    def __init__(self, config: Optional[DetectionConfig] = None) -> None:
        self.config = config or DetectionConfig()
        self._lock = threading.Lock()
        self._session: Any = None
        self._input_name: str = ""
        self._imgsz: int = int(self.config.imgsz or 480)
        self._names: Dict[int, str] = {}
        self.device_info: Dict[str, Any] = {}

    def _load_names(self, model_path: Path, num_classes: int) -> Dict[int, str]:
        sidecar = model_path.with_suffix(".names.json")
        if sidecar.is_file():
            try:
                raw = json.loads(sidecar.read_text(encoding="utf-8"))
                return {int(k): str(v) for k, v in raw.items()}
            except Exception:
                pass
        if num_classes == 14 or "uvh" in model_path.name.lower():
            return dict(UVH26_NAMES)
        if num_classes == 80:
            return dict(COCO_80_NAMES)
        return {i: f"class_{i}" for i in range(num_classes)}

    def load(self) -> Dict[str, Any]:
        import onnxruntime as ort

        model_path = Path(self.config.model_id)
        if not model_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {model_path}")

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        sess_opts.enable_mem_pattern = False

        with self._lock:
            self._session = ort.InferenceSession(
                str(model_path),
                sess_options=sess_opts,
                providers=["CPUExecutionProvider"],
            )
            inp = self._session.get_inputs()[0]
            self._input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and inp.shape[2] > 0:
                self._imgsz = int(inp.shape[2])

            out_shape = self._session.get_outputs()[0].shape
            num_classes = 80
            if len(out_shape) == 3 and isinstance(out_shape[1], int) and out_shape[1] > 4:
                num_classes = int(out_shape[1]) - 4
            self._names = self._load_names(model_path, num_classes)
            self.active_class_names = list(self._names.values())
            self.device_info = {
                "device": "cpu",
                "runtime": "onnxruntime",
                "model": model_path.name,
                "imgsz": self._imgsz,
                "active_classes_count": len(self._names),
            }
        return dict(self.device_info)

    def _letterbox(self, rgb: np.ndarray) -> Tuple[np.ndarray, float, float, float]:
        h, w = rgb.shape[:2]
        sz = self._imgsz
        scale = min(sz / float(w), sz / float(h))
        nw = max(1, int(round(w * scale)))
        nh = max(1, int(round(h * scale)))
        resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((sz, sz, 3), 114, dtype=np.uint8)
        pad_x = (sz - nw) // 2
        pad_y = (sz - nh) // 2
        canvas[pad_y : pad_y + nh, pad_x : pad_x + nw] = resized
        blob = (canvas.astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)[None, ...]
        return np.ascontiguousarray(blob), scale, float(pad_x), float(pad_y)

    def detect_image(self, image: Image.Image, decode_ms: float = 0.0) -> InferenceOutput:
        if self._session is None:
            self.load()

        t_pre = time.perf_counter()
        rgb = np.asarray(image.convert("RGB"))
        orig_h, orig_w = rgb.shape[:2]
        blob, scale, pad_x, pad_y = self._letterbox(rgb)
        preprocess_ms = (time.perf_counter() - t_pre) * 1000.0

        t_inf = time.perf_counter()
        with self._lock:
            raw_out = self._session.run(None, {self._input_name: blob})[0]
        inference_ms = (time.perf_counter() - t_inf) * 1000.0

        t_post = time.perf_counter()
        # Standard Ultralytics YOLO8/11 ONNX output shape: (1, 4 + nc, N)
        pred = raw_out[0]
        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # -> (N, 4 + nc)

        boxes_xywh = pred[:, :4]
        class_scores = pred[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        confidences = class_scores[np.arange(len(class_ids)), class_ids]

        conf_floor = float(self.config.conf_threshold)
        keep = confidences >= conf_floor
        detections: List[Detection] = []

        if np.any(keep):
            b = boxes_xywh[keep]
            c = confidences[keep]
            cls = class_ids[keep]

            # Convert center (cx, cy, w, h) in letterbox coords -> top-left (x1, y1, w, h) in original px
            x1 = (b[:, 0] - b[:, 2] * 0.5 - pad_x) / scale
            y1 = (b[:, 1] - b[:, 3] * 0.5 - pad_y) / scale
            bw = b[:, 2] / scale
            bh = b[:, 3] / scale

            nms_boxes = np.stack([x1, y1, bw, bh], axis=1).tolist()
            idxs = cv2.dnn.NMSBoxes(
                nms_boxes,
                c.tolist(),
                conf_floor,
                float(self.config.iou_threshold),
            )
            if len(idxs) > 0:
                flat_idxs = np.array(idxs).reshape(-1)
                # Sort highest confidence first
                flat_idxs = flat_idxs[np.argsort(-c[flat_idxs])]
                min_area = float(self.config.min_box_area_ratio)
                max_det = int(self.config.max_det)
                for i in flat_idxs:
                    cid = int(cls[i])
                    label = self._names.get(cid, f"class_{cid}")
                    score = float(c[i])
                    if score < STRICT_CONF_CLASSES.get(label.lower(), 0.0):
                        continue
                    bx1 = max(0.0, min(1.0, float(x1[i]) / float(orig_w)))
                    by1 = max(0.0, min(1.0, float(y1[i]) / float(orig_h)))
                    bx2 = max(0.0, min(1.0, float(x1[i] + bw[i]) / float(orig_w)))
                    by2 = max(0.0, min(1.0, float(y1[i] + bh[i]) / float(orig_h)))
                    area = max(0.0, (bx2 - bx1) * (by2 - by1))
                    if area < min_area:
                        continue
                    detections.append(
                        Detection(
                            label=label,
                            confidence=round(score, 4),
                            box_norm=(bx1, by1, bx2, by2),
                            cx=0.5 * (bx1 + bx2),
                            cy=0.5 * (by1 + by2),
                            area=area,
                        )
                    )
                    if len(detections) >= max_det:
                        break

        postprocess_ms = (time.perf_counter() - t_post) * 1000.0
        total_ms = decode_ms + preprocess_ms + inference_ms + postprocess_ms
        return InferenceOutput(
            detections=detections,
            image_size=(orig_w, orig_h),
            device_used="cpu(onnx)",
            decode_ms=round(decode_ms, 2),
            preprocess_ms=round(preprocess_ms, 2),
            inference_ms=round(inference_ms, 2),
            postprocess_ms=round(postprocess_ms, 2),
            server_total_ms=round(total_ms, 2),
        )
