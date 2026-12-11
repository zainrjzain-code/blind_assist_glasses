"""Honest, cautious monocular step (qadam) & approach estimator for BlindAssist.

IMPORTANT SAFETY LIMITATION:
A single RGB camera (ESP32-CAM OV2640) has NO LiDAR, stereo, or ultrasonic
depth sensor. Exact physical distance CANNOT be measured from a single RGB
bounding box. Therefore:
- All step counts (`qadam`) are explicitly marked `is_estimate=True` and
  phrased cautiously ("taqreeban", "andaazan", "qareeb", "door").
- Never outputs meters or model confidence numbers to the user.
- Approaching / stopped trend is computed from smooth box-height growth
  across multiple tracked frames so warnings arrive early and stop repeating
  once the user pauses or the obstacle passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

# Rough reference ratio: fraction of vertical frame height an object typically
# occupies at ~2 steps (~1.4m) on a ~65-degree FOV OV2640 lens.
# Used ONLY for coarse band estimation (immediate / near / medium / far).
REF_HEIGHT_AT_2_STEPS: Dict[str, float] = {
    "person": 0.62,
    "door": 0.72,
    "stairs": 0.42,
    "car": 0.42,
    "bus": 0.55,
    "truck": 0.52,
    "motorcycle": 0.42,
    "bicycle": 0.42,
    "chair": 0.38,
    "dining table": 0.36,
    "table": 0.36,
    "couch": 0.38,
    "sofa": 0.38,
    "bed": 0.38,
    "bench": 0.35,
    "refrigerator": 0.65,
    "suitcase": 0.32,
    "backpack": 0.28,
    "bag": 0.28,
    "potted plant": 0.34,
    "dog": 0.30,
    "cat": 0.22,
    "footpath": 0.32,
    "curb": 0.20,
    "pothole": 0.18,
    "wall": 0.75,
    "bottle": 0.20,
    "cup": 0.16,
    "laptop": 0.24,
    "cell phone": 0.16,
    "tv": 0.34,
    "book": 0.18,
}


@dataclass(frozen=True)
class ProximityEstimate:
    """Coarse, explicitly approximate distance and motion trend for one tracked object."""

    band: str  # "immediate", "near", "medium", "far"
    estimated_steps: Optional[int]  # 1, 2, 3, 4, or None when far/uncertain
    approaching: bool  # True if visually growing over recent frames
    stationary: bool  # True if size has been steady (user likely stopped)
    is_estimate: bool = True  # Always True for monocular RGB camera


def estimate_proximity(
    label: str,
    box_norm: Sequence[float],
    height_history: Sequence[float],
    stationary_frames: int = 0,
) -> ProximityEstimate:
    """Estimate coarse proximity band and approximate qadam count from a monocular box.

    Uses both relative object height (compared against a coarse class reference)
    and bottom-edge vertical position (`y2`, ground-plane cue).
    """
    x1, y1, x2, y2 = [float(v) for v in box_norm]
    box_h = max(0.01, y2 - y1)
    box_w = max(0.01, x2 - x1)
    key = label.strip().lower()
    ref_h = REF_HEIGHT_AT_2_STEPS.get(key)

    if ref_h is not None:
        # Inverse scaling: taller than ref_h -> closer than ~2 steps
        raw_steps = 2.0 * (ref_h / box_h)
        # Ground-plane reinforcement: if bottom edge is very low in frame (near feet)
        if y2 >= 0.92 and raw_steps > 1.3:
            raw_steps *= 0.80
        # Very wide object filling almost whole frame -> immediate obstacle
        if box_w >= 0.78 and box_h >= 0.45:
            raw_steps = min(raw_steps, 1.0)
    else:
        # Unknown class: fall back strictly to conservative visual occupancy
        area = box_w * box_h
        if area >= 0.35 or (box_h >= 0.65 and y2 >= 0.85):
            raw_steps = 1.0
        elif area >= 0.14 or box_h >= 0.40:
            raw_steps = 2.0
        elif area >= 0.05:
            raw_steps = 3.5
        else:
            raw_steps = 6.0

    if raw_steps <= 1.35:
        band = "immediate"
        steps: Optional[int] = 1
    elif raw_steps <= 2.55:
        band = "near"
        steps = 2
    elif raw_steps <= 4.3:
        band = "medium"
        steps = 3 if raw_steps <= 3.4 else 4
    else:
        band = "far"
        steps = None

    approaching = False
    if len(height_history) >= 3:
        # Compare mean of oldest 2 samples vs newest 2 samples to resist single-frame jitter
        early = sum(height_history[:2]) / 2.0
        recent = sum(height_history[-2:]) / 2.0
        if early > 0.01 and (recent - early) / early >= 0.10:
            approaching = True

    stationary = (not approaching) and (stationary_frames >= 5)

    return ProximityEstimate(
        band=band,
        estimated_steps=steps,
        approaching=approaching,
        stationary=stationary,
        is_estimate=True,
    )
