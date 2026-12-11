"""Unit tests for the optional Pakistani / South Asian dual-model detector combiner."""

from __future__ import annotations

import unittest

from audio.urdu_navigator_tts import format_scene_graph_guidance
from detection.combined_detector import (
    canonicalize_specialist_label,
    merge_dual_detections,
)
from detection.yolo_detector import Detection


def _det(label: str, box: tuple[float, float, float, float], conf: float = 0.80) -> Detection:
    x1, y1, x2, y2 = box
    return Detection(
        label=label,
        confidence=conf,
        box_norm=box,
        cx=(x1 + x2) / 2.0,
        cy=(y1 + y2) / 2.0,
        area=max(0.0, (x2 - x1) * (y2 - y1)),
    )


class TestCombinedPakistaniDetector(unittest.TestCase):
    def test_canonicalizes_south_asian_classes_and_drops_other(self) -> None:
        self.assertEqual(canonicalize_specialist_label("Three-wheeler"), "rickshaw")
        self.assertEqual(canonicalize_specialist_label("chingchi"), "rickshaw")
        self.assertEqual(canonicalize_specialist_label("Two-wheeler"), "motorcycle")
        self.assertEqual(canonicalize_specialist_label("Mini-bus"), "bus")
        self.assertEqual(canonicalize_specialist_label("Hatchback"), "car")
        self.assertEqual(canonicalize_specialist_label("LCV"), "car")
        self.assertEqual(canonicalize_specialist_label("rehri"), "cart")
        self.assertIsNone(canonicalize_specialist_label("Other"))

    def test_rickshaw_overrides_overlapping_generic_car_without_duplicates(self) -> None:
        primary = [
            _det("car", (0.30, 0.35, 0.65, 0.80), conf=0.72),
            _det("person", (0.05, 0.25, 0.22, 0.78), conf=0.88),
            _det("chair", (0.72, 0.45, 0.92, 0.82), conf=0.75),
        ]
        specialist = [
            _det("Three-wheeler", (0.31, 0.36, 0.64, 0.79), conf=0.68),  # overlaps generic car!
            _det("Other", (0.10, 0.10, 0.20, 0.20), conf=0.90),          # must be ignored!
        ]
        merged = merge_dual_detections(primary, specialist, iou_threshold=0.42)
        labels = [d.label for d in merged]
        self.assertEqual(len(merged), 3)
        self.assertIn("rickshaw", labels)
        self.assertNotIn("car", labels)
        self.assertIn("person", labels)
        self.assertIn("chair", labels)

    def test_everyday_urdu_phrasing_for_rickshaw_and_rehri(self) -> None:
        msg_rik = format_scene_graph_guidance(
            label="rickshaw",
            zone="center",
            band="immediate",
            estimated_steps=None,
            motion_state="approaching_user",
            stage="stop",
            direction_confident=True,
        )
        self.assertIn("riksha", msg_rik.roman_urdu.lower())
        self.assertIn("رکشہ", msg_rik.urdu_tts)

        msg_cart = format_scene_graph_guidance(
            label="cart",
            zone="left",
            band="near",
            estimated_steps=None,
            motion_state="crossing_path",
            stage="slow",
            direction_confident=True,
        )
        self.assertIn("rehri", msg_cart.roman_urdu.lower())
        self.assertIn("ریڑھی", msg_cart.urdu_tts)


if __name__ == "__main__":
    unittest.main()
