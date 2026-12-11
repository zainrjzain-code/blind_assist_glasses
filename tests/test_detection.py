"""Unit and pipeline tests for Phase 1 detection, decoding, telemetry, and Colab bridge."""

import base64
import io
import unittest

from PIL import Image

from config.settings import DetectionConfig
from detection.yolo_detector import YOLODetector, decode_base64_image
from interface.colab_bridge import Phase1FrameProcessor
from utils.metrics import FrameTiming, PerformanceMonitor


class _TensorStub:
    def __init__(self, value):
        self._value = value

    def tolist(self):
        return list(self._value)

    def item(self):
        return self._value


class _BoxStub:
    def __init__(self, xyxyn, cls_id, conf):
        self.xyxyn = [_TensorStub(xyxyn)]
        self.cls = [_TensorStub(cls_id)]
        self.conf = [_TensorStub(conf)]


class _ResultStub:
    def __init__(self, boxes, speed=None):
        self.boxes = boxes
        self.names = {0: "person", 56: "chair", 39: "bottle"}
        self.speed = speed or {"preprocess": 2.1, "inference": 12.4, "postprocess": 1.5}


class _ModelStub:
    def __init__(self, scenarios):
        self.device = "cuda:0"
        self._scenarios = list(scenarios)
        self._idx = 0
        self.last_kwargs = None

    def predict(self, **kwargs):
        self.last_kwargs = kwargs
        if self._idx < len(self._scenarios):
            item = self._scenarios[self._idx]
            self._idx += 1
        else:
            item = self._scenarios[-1]
        if isinstance(item, Exception):
            raise item
        return [item]


def _make_jpeg_data_url(width=800, height=600) -> str:
    img = Image.new("RGB", (width, height), color=(20, 120, 200))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=75)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


class TestPhase1DetectionPipeline(unittest.TestCase):
    def test_decode_base64_resizes_preserving_aspect_ratio(self):
        data_url = _make_jpeg_data_url(1280, 720)
        img, decode_ms = decode_base64_image(data_url, max_width=640)
        self.assertEqual(img.size, (640, 360))
        self.assertGreaterEqual(decode_ms, 0.0)

    def test_decode_rejects_empty_and_corrupt_payloads(self):
        with self.assertRaises(ValueError):
            decode_base64_image("")
        with self.assertRaises(ValueError):
            decode_base64_image("data:image/jpeg;base64,not_valid_base64!!!")
        with self.assertRaises(ValueError):
            bad = base64.b64encode(b"not an image").decode("ascii")
            decode_base64_image(f"data:image/jpeg;base64,{bad}")

    def test_detector_filters_tiny_boxes_and_avoids_deprecated_half(self):
        stub_model = _ModelStub([
            _ResultStub([]),  # warmup
            _ResultStub([
                _BoxStub([0.1, 0.2, 0.4, 0.8], 0, 0.91),
                _BoxStub([0.0, 0.0, 0.01, 0.01], 39, 0.85),  # area 0.0001 < 0.002 -> filtered
            ]),
        ])
        det = YOLODetector(config=DetectionConfig(), model=stub_model, device="cuda:0")
        det.load()
        out = det.detect_base64(_make_jpeg_data_url(640, 480))

        self.assertNotIn("half", stub_model.last_kwargs)
        self.assertEqual(len(out.detections), 1)
        self.assertEqual(out.detections[0].label, "person")
        self.assertEqual(out.inference_ms, 12.4)
        self.assertEqual(out.device_used, "cuda:0")

    def test_frame_processor_handles_empty_detections_and_errors(self):
        stub_model = _ModelStub([
            _ResultStub([]),  # warmup
            _ResultStub([]),  # empty scene
            RuntimeError("CUDA out of memory"),
        ])
        det = YOLODetector(config=DetectionConfig(), model=stub_model, device="cuda:0")
        det.load()
        proc = Phase1FrameProcessor(det)

        r_empty = proc.process_frame(_make_jpeg_data_url(), reset=True)
        self.assertTrue(r_empty["ok"])
        self.assertEqual(r_empty["objects"], [])
        self.assertEqual(r_empty["perf"]["total_frames"], 1)

        r_err = proc.process_frame(_make_jpeg_data_url())
        self.assertFalse(r_err["ok"])
        self.assertIn("RuntimeError", r_err["error"])
        self.assertEqual(r_err["perf"]["failed_frames"], 1)

    def test_performance_monitor_distinguishes_model_and_effective_fps(self):
        mon = PerformanceMonitor(window_size=10)
        for i in range(5):
            mon.record_success(
                FrameTiming(inference_ms=10.0, server_total_ms=25.0, end_to_end_ms=250.0),
                timestamp_s=100.0 + i * 0.25,
                detection_count=1,
            )
        s = mon.summary()
        self.assertEqual(s["model_inference_fps"], 100.0)
        self.assertEqual(s["effective_e2e_fps"], 4.0)


if __name__ == "__main__":
    unittest.main()
