"""Horizontal scene zone estimation (Left / Center / Right) without distance claims."""

from __future__ import annotations

from typing import Tuple

from config.settings import ZoneConfig


def estimate_horizontal_zone(
    cx_norm: float,
    config: ZoneConfig = ZoneConfig(),
) -> str:
    """Map normalized horizontal center coordinate [0, 1] to 'left', 'center', or 'right'."""
    if cx_norm < 0.0 or cx_norm > 1.0:
        cx_norm = min(1.0, max(0.0, cx_norm))

    if cx_norm < config.left_boundary:
        return "left"
    if cx_norm > config.right_boundary:
        return "right"
    return "center"


def zone_from_box(
    box_norm: Tuple[float, float, float, float],
    config: ZoneConfig = ZoneConfig(),
    center_overlap_threshold: float = 0.30,
) -> str:
    """Estimate horizontal zone from normalized (x1, y1, x2, y2) bounding box.

    Checks BOTH box center AND horizontal overlap with the center walking corridor
    `[left_boundary, right_boundary]` so a wide vehicle/wall/table encroaching
    significantly into the center path is classified as 'center' rather than 'left'/'right'.
    """
    x1 = min(1.0, max(0.0, float(box_norm[0])))
    x2 = min(1.0, max(0.0, float(box_norm[2])))
    if x2 < x1:
        x1, x2 = x2, x1

    corridor_w = max(1e-6, config.right_boundary - config.left_boundary)
    overlap = max(0.0, min(x2, config.right_boundary) - max(x1, config.left_boundary))
    if (overlap / corridor_w) >= center_overlap_threshold:
        return "center"

    cx = (x1 + x2) / 2.0
    return estimate_horizontal_zone(cx, config=config)
