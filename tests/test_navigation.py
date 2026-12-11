"""Unit tests for safety-first blind navigation, qadam estimation, and interruptible priority audio."""

from __future__ import annotations

import tempfile
import threading
import time
import unittest
from pathlib import Path

from audio.priority_speaker import (
    PRIORITY_CRITICAL,
    PRIORITY_INFO,
    PRIORITY_NAVIGATION,
    PriorityUrduSpeaker,
    tune_urdu_for_piper,
)
from audio.urdu_navigator_tts import (
    format_network_lost,
    format_path_cleared,
    format_uncertain_obstacle_caution,
)
from detection.object_tracker import ObjectTracker
from detection.yolo_detector import Detection
from intelligence.distance_estimator import estimate_proximity
from intelligence.navigation_planner import NavigationPlanner


def _det(label: str, x1: float, y1: float, x2: float, y2: float, conf: float = 0.80) -> Detection:
    return Detection(
        label=label,
        confidence=conf,
        box_norm=(x1, y1, x2, y2),
        cx=(x1 + x2) / 2.0,
        cy=(y1 + y2) / 2.0,
        area=max(0.0, x2 - x1) * max(0.0, y2 - y1),
    )


class TestBlindNavigationLogic(unittest.TestCase):
    def test_distance_estimator_uses_honest_qadam_estimates_and_never_meters(self):
        # Chair at roughly 2 steps (ref height 0.38)
        p_near = estimate_proximity("chair", (0.35, 0.40, 0.65, 0.78), [0.36, 0.37, 0.38])
        self.assertTrue(p_near.is_estimate)
        self.assertEqual(p_near.band, "near")
        self.assertEqual(p_near.estimated_steps, 2)

        # Person very close (filling 88% height) -> immediate (~1 qadam)
        p_imm = estimate_proximity("person", (0.25, 0.08, 0.75, 0.96), [0.65, 0.75, 0.88])
        self.assertEqual(p_imm.band, "immediate")
        self.assertEqual(p_imm.estimated_steps, 1)
        self.assertTrue(p_imm.approaching)

    def test_progressive_footpath_and_curb_guidance_flow(self):
        tracker = ObjectTracker()
        planner = NavigationPlanner(min_confirmed_hits=2)

        # 1. Footpath at ~2 steps ahead (confirmed on frame 2)
        fp_far = _det("footpath", 0.30, 0.55, 0.70, 0.85, conf=0.82)
        tracker.update([fp_far])
        t2 = tracker.update([fp_far])
        a1 = planner.evaluate(t2, now_s=10.0)
        self.assertTrue(a1.should_speak)
        self.assertIn("do qadam", a1.roman_urdu.lower())
        self.assertIn("footpath", a1.roman_urdu.lower())
        self.assertNotIn("meter", a1.roman_urdu.lower())

        # 2. Approaching footpath (growing height) -> slow down
        t3 = tracker.update([_det("footpath", 0.28, 0.50, 0.72, 0.87, conf=0.85)])
        t4 = tracker.update([_det("footpath", 0.25, 0.45, 0.75, 0.90, conf=0.86)])
        a2 = planner.evaluate(t4, now_s=13.0)
        self.assertTrue(a2.should_speak)
        self.assertIn("aram se chalein", a2.roman_urdu.lower())

        # 3. Curb / footpath edge right at feet (immediate) -> CRITICAL stop!
        curb = _det("curb", 0.20, 0.65, 0.80, 0.98, conf=0.85)
        tracker.update([curb])
        t_curb = tracker.update([curb])
        a3 = planner.evaluate(t_curb, now_s=15.0)
        self.assertTrue(a3.should_speak)
        self.assertEqual(a3.priority, PRIORITY_CRITICAL)
        self.assertTrue(a3.interrupt)
        self.assertEqual(a3.roman_urdu, "Ruk jayein, samne footpath ka kinara hai.")

        # 4. User pauses at curb edge (stationary >= 5 frames) -> step up guidance, NOT endless "ruk jayein"
        for _ in range(6):
            t_curb = tracker.update([curb])
        a4 = planner.evaluate(t_curb, now_s=18.0)
        self.assertTrue(a4.should_speak)
        self.assertIn("qadam utha kar footpath par charh jayein", a4.roman_urdu.lower())

    def test_uncertain_center_detection_speaks_caution_never_safe_claim(self):
        tracker = ObjectTracker()
        planner = NavigationPlanner(min_confirmed_hits=2, uncertain_conf_ceiling=0.44)

        # Low-confidence close obstacle directly ahead
        low_conf_box = _det("chair", 0.30, 0.30, 0.70, 0.92, conf=0.38)
        tracker.update([low_conf_box])
        t2 = tracker.update([low_conf_box])
        alert = planner.evaluate(t2, now_s=10.0)
        self.assertTrue(alert.should_speak)
        self.assertEqual(alert.roman_urdu, format_uncertain_obstacle_caution().roman_urdu)
        self.assertNotIn("mehfooz", alert.roman_urdu.lower())
        self.assertNotIn("footpath", alert.roman_urdu.lower())

    def test_safety_priority_ranks_danger_above_secondary_items_and_skips_far_clutter(self):
        tracker = ObjectTracker()
        planner = NavigationPlanner(min_confirmed_hits=2)

        # Car on left (danger tier 0), chair center (tier 1), far bottle right (tier 3 far -> ignored!)
        dets = [
            _det("bottle", 0.78, 0.45, 0.83, 0.53, conf=0.88),  # far small bottle
            _det("chair", 0.40, 0.45, 0.60, 0.80, conf=0.80),   # near chair center
            _det("car", 0.05, 0.35, 0.30, 0.72, conf=0.78),     # near car left
        ]
        tracker.update(dets)
        t2 = tracker.update(dets)
        alert = planner.evaluate(t2, now_s=10.0)
        self.assertTrue(alert.should_speak)
        labels = [m["label"] for m in alert.items]
        self.assertEqual(labels[0], "car")
        self.assertIn("chair", labels)
        self.assertNotIn("bottle", labels)  # Far secondary clutter suppressed!

    def test_user_stopped_suppresses_repeated_stop_and_clears_when_passed(self):
        tracker = ObjectTracker()
        planner = NavigationPlanner(min_confirmed_hits=2, clear_after_empty_s=2.0)

        # Immediate person directly ahead -> CRITICAL stop
        close_person = _det("person", 0.22, 0.05, 0.78, 0.97, conf=0.90)
        tracker.update([close_person])
        t2 = tracker.update([close_person])
        a1 = planner.evaluate(t2, now_s=10.0)
        self.assertTrue(a1.should_speak)
        self.assertEqual(a1.priority, PRIORITY_CRITICAL)
        self.assertIn("ruk jayein", a1.roman_urdu.lower())

        # User stops walking (6 stationary frames) -> MUST NOT keep repeating "ruk jaiye"
        for _ in range(6):
            t_still = tracker.update([close_person])
        a_still = planner.evaluate(t_still, now_s=16.0)
        self.assertFalse(a_still.should_speak)
        self.assertEqual(a_still.reason, "user_stopped_no_repeat")

        # Obstacle passes / leaves path -> after clear_after_empty_s, clear warning cleanly
        for _ in range(4):
            t_empty = tracker.update([])
        a_clear = planner.evaluate(t_empty, now_s=20.0)
        self.assertTrue(a_clear.should_speak)
        self.assertEqual(a_clear.roman_urdu, format_path_cleared().roman_urdu)

    def test_uncalibrated_or_full_width_direction_does_not_claim_left_right(self):
        tracker = ObjectTracker()
        planner = NavigationPlanner(min_confirmed_hits=2)
        box = _det("chair", 0.05, 0.40, 0.25, 0.80, conf=0.85)
        tracker.update([box])
        t2 = tracker.update([box])
        alert = planner.evaluate(t2, now_s=10.0, direction_calibrated=False)
        self.assertTrue(alert.should_speak)
        self.assertNotIn("baayein", alert.roman_urdu.lower())
        self.assertNotIn("daayein", alert.roman_urdu.lower())

    def test_priority_speaker_interrupts_info_for_critical_with_zero_overlap(self):
        events = []
        active_count = [0]
        max_concurrent = [0]
        started_info = threading.Event()

        def mock_play(job, cancel_ev):
            active_count[0] += 1
            max_concurrent[0] = max(max_concurrent[0], active_count[0])
            events.append(("start", job.priority, job.roman_urdu))
            if job.priority == PRIORITY_INFO:
                started_info.set()
            deadline = time.monotonic() + 0.6
            interrupted = False
            while time.monotonic() < deadline:
                if cancel_ev.is_set():
                    interrupted = True
                    break
                time.sleep(0.01)
            events.append(("interrupted" if interrupted else "done", job.priority, job.roman_urdu))
            active_count[0] -= 1
            return not interrupted

        with tempfile.TemporaryDirectory() as td:
            spk = PriorityUrduSpeaker(cache_dir=Path(td), test_play_fn=mock_play)
            try:
                spk.enqueue("Baayein taraf botal hai.", "بائیں طرف بوتل ہے۔", priority=PRIORITY_INFO, interrupt=False)
                self.assertTrue(started_info.wait(timeout=1.5))

                # Critical safety alert MUST interrupt the lower-priority info speech!
                spk.enqueue("Ruk jaiye, bilkul aagay shakhs hai.", "رک جائیے، بالکل آگے شخص ہے۔", priority=PRIORITY_CRITICAL, interrupt=True)
                time.sleep(0.9)
            finally:
                spk.stop()

        self.assertEqual(max_concurrent[0], 1, "Audio clips must NEVER overlap!")
        self.assertGreaterEqual(spk.interruptions_count, 1)
        self.assertIn(("interrupted", PRIORITY_INFO, "Baayein taraf botal hai."), events)
        self.assertIn(("done", PRIORITY_CRITICAL, "Ruk jaiye, bilkul aagay shakhs hai."), events)

    def test_piper_pronunciation_tuning_and_static_alerts(self):
        tuned = tune_urdu_for_piper("آپ کے تقریباً دو قدم آگے فٹ پاتھ ہے۔")
        self.assertIn("فُٹ پاتھ", tuned)
        self.assertIn("تقریبن", tuned)
        net = format_network_lost()
        self.assertIn("ruk jayein", net.roman_urdu.lower())


if __name__ == "__main__":
    unittest.main()
