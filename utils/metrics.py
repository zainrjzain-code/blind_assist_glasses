"""Rolling latency and FPS telemetry utilities for BlindAssist."""

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, Optional


@dataclass
class FrameTiming:
    """Per-frame timing breakdown in milliseconds."""

    capture_ms: float = 0.0
    transfer_ms: float = 0.0
    decode_ms: float = 0.0
    preprocess_ms: float = 0.0
    inference_ms: float = 0.0
    postprocess_ms: float = 0.0
    server_total_ms: float = 0.0
    end_to_end_ms: float = 0.0


class PerformanceMonitor:
    """Computes rolling latency stats, model-only FPS, and effective end-to-end FPS."""

    def __init__(self, window_size: int = 30) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        self._window_size = window_size
        self._samples: Deque[FrameTiming] = deque(maxlen=window_size)
        self._frame_timestamps: Deque[float] = deque(maxlen=window_size)
        self.total_frames: int = 0
        self.failed_frames: int = 0
        self.empty_frames: int = 0

    def record_success(
        self,
        timing: FrameTiming,
        timestamp_s: float,
        detection_count: int,
    ) -> None:
        """Record a successfully processed frame."""
        self.total_frames += 1
        if detection_count == 0:
            self.empty_frames += 1
        self._samples.append(timing)
        self._frame_timestamps.append(timestamp_s)

    def record_failure(self) -> None:
        """Record a failed frame processing attempt."""
        self.total_frames += 1
        self.failed_frames += 1

    def summary(self) -> Dict[str, Optional[float]]:
        """Return rolling averages and FPS metrics."""
        n = len(self._samples)
        failure_rate = (
            (self.failed_frames / self.total_frames) * 100.0
            if self.total_frames > 0
            else 0.0
        )
        if n == 0:
            return {
                "samples": 0,
                "total_frames": self.total_frames,
                "failed_frames": self.failed_frames,
                "failure_rate_pct": round(failure_rate, 2),
                "avg_decode_ms": 0.0,
                "avg_preprocess_ms": 0.0,
                "avg_inference_ms": 0.0,
                "avg_postprocess_ms": 0.0,
                "avg_server_total_ms": 0.0,
                "avg_end_to_end_ms": 0.0,
                "model_inference_fps": 0.0,
                "effective_e2e_fps": 0.0,
            }

        def avg(attr: str) -> float:
            return sum(getattr(s, attr) for s in self._samples) / n

        avg_inf = avg("inference_ms")
        avg_e2e = avg("end_to_end_ms")
        model_fps = (1000.0 / avg_inf) if avg_inf > 0 else 0.0

        effective_fps = 0.0
        if len(self._frame_timestamps) >= 2:
            span = self._frame_timestamps[-1] - self._frame_timestamps[0]
            if span > 0:
                effective_fps = (len(self._frame_timestamps) - 1) / span
        elif avg_e2e > 0:
            effective_fps = 1000.0 / avg_e2e

        failure_rate = (
            (self.failed_frames / self.total_frames) * 100.0
            if self.total_frames > 0
            else 0.0
        )

        return {
            "samples": n,
            "total_frames": self.total_frames,
            "failed_frames": self.failed_frames,
            "failure_rate_pct": round(failure_rate, 2),
            "avg_decode_ms": round(avg("decode_ms"), 2),
            "avg_preprocess_ms": round(avg("preprocess_ms"), 2),
            "avg_inference_ms": round(avg_inf, 2),
            "avg_postprocess_ms": round(avg("postprocess_ms"), 2),
            "avg_server_total_ms": round(avg("server_total_ms"), 2),
            "avg_end_to_end_ms": round(avg_e2e, 2),
            "model_inference_fps": round(model_fps, 2),
            "effective_e2e_fps": round(effective_fps, 2),
        }
