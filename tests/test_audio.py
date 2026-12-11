"""Unit tests for Phase 2 positioning, tracking, and modular English/Roman Urdu speech."""

import unittest

from audio.english_tts import format_english_announcement
from audio.roman_urdu_tts import format_roman_urdu_announcement
from audio.urdu_tts import format_urdu_announcement
from config.settings import SpeechConfig, ZoneConfig
from detection.object_tracker import ObjectTracker
from detection.yolo_detector import Detection
from intelligence.announcement_manager import AnnouncementManager
from intelligence.position_estimator import estimate_horizontal_zone


def _det(label: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.85) -> Detection:
    return Detection(
        label=label,
        confidence=conf,
        box_norm=(x1, y1, x2, y2),
        cx=(x1 + x2) / 2.0,
        cy=(y1 + y2) / 2.0,
        area=max(0.0, x2 - x1) * max(0.0, y2 - y1),
    )


class TestPositionTrackingAndAudio(unittest.TestCase):
    def test_horizontal_zones(self):
        cfg = ZoneConfig(left_boundary=0.35, right_boundary=0.65)
        self.assertEqual(estimate_horizontal_zone(0.15, cfg), "left")
        self.assertEqual(estimate_horizontal_zone(0.50, cfg), "center")
        self.assertEqual(estimate_horizontal_zone(0.85, cfg), "right")

    def test_tracker_confirmation_and_zone_hysteresis(self):
        tracker = ObjectTracker()
        # Frame 1: left (cx = 0.30 < 0.35)
        tracks = tracker.update([_det("chair", 0.20, 0.3, 0.40, 0.8)])
        self.assertEqual(len(tracks), 1)
        self.assertEqual(tracks[0].hits, 1)
        self.assertEqual(tracks[0].zone, "left")

        # Frame 2: shifts across boundary into center (cx = 0.40, pending 1 -> stays left)
        tracks = tracker.update([_det("chair", 0.30, 0.3, 0.50, 0.8)])
        self.assertEqual(tracks[0].hits, 2)
        self.assertEqual(tracks[0].zone, "left")

        # Frame 3: stays in center (pending 2 -> switches to center)
        tracks = tracker.update([_det("chair", 0.31, 0.3, 0.51, 0.8)])
        self.assertEqual(tracks[0].hits, 3)
        self.assertEqual(tracks[0].zone, "center")

    def test_english_and_roman_urdu_formatting(self):
        en = format_english_announcement([("chair", "center", 1), ("person", "left", 2)])
        self.assertEqual(en, "A chair is in front of you. Two people are on your left.")

        ur = format_roman_urdu_announcement([("chair", "center", 1), ("person", "left", 2)])
        self.assertEqual(ur, "Aagay aik kursi hai. Baayi taraf do log hain.")

    def test_announcement_manager_cooldown_and_priority(self):
        cfg = SpeechConfig(same_scene_cooldown_s=5.0, min_utterance_gap_s=2.0, language="en")
        tracker = ObjectTracker(speech_cfg=cfg)
        mgr = AnnouncementManager(config=cfg)

        # Frame 1: unconfirmed (hits=1) -> should not speak
        t1 = tracker.update([_det("chair", 0.4, 0.3, 0.6, 0.8), _det("bottle", 0.05, 0.4, 0.15, 0.7)])
        p1 = mgr.plan(t1, now_s=10.0)
        self.assertFalse(p1.should_speak)

        # Frame 2: confirmed -> center chair prioritized before left bottle
        t2 = tracker.update([_det("chair", 0.4, 0.3, 0.6, 0.8), _det("bottle", 0.05, 0.4, 0.15, 0.7)])
        p2 = mgr.plan(t2, now_s=10.5)
        self.assertTrue(p2.should_speak)
        self.assertEqual(p2.text, "A chair is in front of you. A bottle is on your left.")
        mgr.mark_spoken(p2, now_s=10.5)

        # Same scene within cooldown -> suppressed
        p3 = mgr.plan(t2, now_s=13.0)
        self.assertFalse(p3.should_speak)

        # Audio busy -> suppressed even after cooldown
        p4 = mgr.plan(t2, now_s=20.0, audio_busy=True)
        self.assertFalse(p4.should_speak)
        self.assertEqual(p4.reason, "audio_busy")

        # Cooldown expired & not busy -> allowed again
        p5 = mgr.plan(t2, now_s=20.0, audio_busy=False)
        self.assertTrue(p5.should_speak)

    def test_flicker_does_not_bypass_group_cooldown(self):
        cfg = SpeechConfig(same_scene_cooldown_s=5.0, min_utterance_gap_s=2.0, language="en")
        tracker = ObjectTracker(speech_cfg=cfg)
        mgr = AnnouncementManager(config=cfg)

        tracker.update([_det("chair", 0.4, 0.3, 0.6, 0.8)])
        t2 = tracker.update([_det("chair", 0.4, 0.3, 0.6, 0.8)])
        p1 = mgr.plan(t2, now_s=10.0)
        self.assertTrue(p1.should_speak)
        mgr.mark_spoken(p1, now_s=10.0)

        # Simulate brief empty frame (object flickers out)
        p_empty = mgr.plan([], now_s=12.5)
        self.assertFalse(p_empty.should_speak)

        # Object returns 3.5s after initial speech (still inside 5s cooldown) -> must stay suppressed
        p_return = mgr.plan(t2, now_s=13.5)
        self.assertFalse(p_return.should_speak)
        self.assertEqual(p_return.reason, "group_cooldown")

    def test_plural_only_english_nouns(self):
        self.assertEqual(
            format_english_announcement([("scissors", "left", 1)]),
            "Scissors are on your left.",
        )

    def test_natural_multi_object_urdu_formatting(self):
        # Single object
        self.assertEqual(
            format_urdu_announcement([("person", "center", 1)]),
            "آپ کے سامنے ایک شخص ہے۔",
        )
        # Multiple objects in same zone + another zone -> one connected smooth Urdu sentence
        multi = format_urdu_announcement(
            [("chair", "center", 1), ("bottle", "center", 1), ("person", "left", 2), ("laptop", "right", 1)]
        )
        self.assertEqual(
            multi,
            "آپ کے سامنے ایک کرسی اور ایک بوتل ہیں، بائیں طرف دو لوگ ہیں، اور دائیں طرف ایک لیپ ٹاپ ہے۔",
        )

    def test_blind_safety_priority_orders_hazards_first(self):
        cfg = SpeechConfig(same_scene_cooldown_s=5.0, min_utterance_gap_s=1.0, language="ur", max_objects_per_utterance=6)
        tracker = ObjectTracker(speech_cfg=cfg)
        mgr = AnnouncementManager(config=cfg)

        # Frame 1 & 2: bottle (larger area) + person (smaller area) both in center, plus chair on left
        dets = [
            _det("bottle", 0.36, 0.2, 0.64, 0.9, conf=0.80),
            _det("person", 0.45, 0.3, 0.55, 0.7, conf=0.85),
            _det("chair", 0.05, 0.4, 0.25, 0.8, conf=0.75),
        ]
        tracker.update(dets)
        t2 = tracker.update(dets)
        plan = mgr.plan(t2, now_s=10.0)
        self.assertTrue(plan.should_speak)
        # Person (Tier 0) MUST come before bottle (Tier 2) in center!
        self.assertEqual(plan.items[0][0], "person")
        self.assertEqual(plan.items[1][0], "bottle")
        self.assertEqual(plan.items[2][0], "chair")
        self.assertEqual(
            plan.text,
            "آپ کے سامنے ایک شخص اور ایک بوتل ہیں، اور بائیں طرف ایک کرسی ہے۔",
        )

    def test_multi_object_survives_single_frame_flicker(self):
        cfg = SpeechConfig(same_scene_cooldown_s=5.0, min_utterance_gap_s=1.0, language="ur", max_objects_per_utterance=6)
        tracker = ObjectTracker(speech_cfg=cfg)
        mgr = AnnouncementManager(config=cfg)

        # Frame 1 & 2: person + chair both present
        tracker.update([_det("person", 0.4, 0.2, 0.6, 0.8), _det("chair", 0.05, 0.4, 0.25, 0.8)])
        tracker.update([_det("person", 0.4, 0.2, 0.6, 0.8), _det("chair", 0.05, 0.4, 0.25, 0.8)])
        # Frame 3: chair flickers out for 1 frame -> recent_tracks(max_missed=2) preserves BOTH!
        tracker.update([_det("person", 0.4, 0.2, 0.6, 0.8)])
        recent = tracker.recent_tracks(max_missed=2)
        plan = mgr.plan(recent, now_s=10.0)
        self.assertTrue(plan.should_speak)
        self.assertEqual(len(plan.items), 2)
        self.assertEqual(plan.text, "آپ کے سامنے ایک شخص ہے، اور بائیں طرف ایک کرسی ہے۔")


if __name__ == "__main__":
    unittest.main()
