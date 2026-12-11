"""Central configuration for BlindAssist prototype."""

from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass(frozen=True)
class DetectionConfig:
    """Configuration for Phase 1 visual detection pipeline."""

    model_id: str = "yolo11n.pt"
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    imgsz: int = 320
    max_det: int = 20
    min_box_area_ratio: float = 0.002
    max_frame_width: int = 640
    capture_interval_ms: int = 250
    callback_timeout_ms: int = 6000
    jpeg_quality: float = 0.6
    vocabulary: Optional[Tuple[str, ...]] = None


@dataclass(frozen=True)
class ZoneConfig:
    """Horizontal frame zones based on normalized center X in [0, 1]."""

    left_boundary: float = 0.35
    right_boundary: float = 0.65
    hysteresis_frames: int = 2


@dataclass(frozen=True)
class SpeechConfig:
    """Configuration for Phase 2 non-repetitive speech management."""

    language: str = "en"  # "en" or "ur-roman"
    same_scene_cooldown_s: float = 5.0
    min_utterance_gap_s: float = 2.0
    max_objects_per_utterance: int = 3
    require_confirmed_tracks: bool = True
    min_track_hits: int = 2
    max_missed_frames: int = 3
    match_distance_threshold: float = 0.25
