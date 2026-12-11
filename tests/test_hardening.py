"""Safety & reliability hardening tests covering Phase 2 A–H requirements."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

from audio.priority_speaker import (
    PRIORITY_CRITICAL,
    PRIORITY_NAVIGATION,
    PriorityUrduSpeaker,
    SpeechJob,
    is_expired,
    validate_piper_files,
)
from audio.urdu_navigator_tts import format_path_cleared, format_uncertain_obstacle_caution
from config.settings import DetectionConfig, ZoneConfig
from detection.object_tracker import TrackedObject
from detection.yolo_detector import YOLODetector
from intelligence.position_estimator import zone_from_box
from intelligence.scene_graph import SceneGraphPlanner, TemporalSceneGraph


def _track(
    tid: int,
    label: str,
    zone: str,
    box: tuple[float, float, float, float],
    conf: float = 0.80,
    hits: int = 3,
    vx: float = 0.0,
    vx_per_s: float = 0.0,
    height_history: list[float] | None = None,
) -> TrackedObject:
    x1, y1, x2, y2 = box
    hh = height_history if height_history is not None else [max(0.01, y2 - y1)]
    return TrackedObject(
        track_id=tid,
        label=label,
        box_norm=box,
        confidence=conf,
        cx=(x1 + x2) / 2.0,
        cy=(y1 + y2) / 2.0,
        area=max(0.0, (x2 - x1) * (y2 - y1)),
        zone=zone,
        hits=hits,
        missed=0,
        height_history=hh,
        vx=vx,
        vx_per_s=vx_per_s,
    )


class TestHardeningSafetyChecklist(unittest.TestCase):
    def test_piper_fail_fast_missing_onnx_or_json(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            fake_onnx = Path(td) / "missing.onnx"
            with self.assertRaises(RuntimeError):
                validate_piper_files(fake_onnx)

            # Create .onnx without .onnx.json -> MUST still fail fast!
            fake_onnx.write_bytes(b"dummy")
            with self.assertRaises(RuntimeError) as ctx:
                PriorityUrduSpeaker(
                    cache_dir=Path(td) / "cache",
                    piper_model_path=fake_onnx,
                    backend_preference="piper",
                )
            self.assertIn("missing.onnx.json", str(ctx.exception))

    def test_distinct_critical_alerts_preserved_and_ttl_expiry(self) -> None:
        played: list[str] = []
        gate = threading.Event()

        def mock_play(job: SpeechJob, cancel_ev: threading.Event) -> bool:
            if not gate.is_set():
                gate.wait(timeout=0.4)
            played.append(job.signature)
            return True

        # Direct TTL helper test
        old_nav = SpeechJob(PRIORITY_NAVIGATION, False, "a", "a", created_at=10.0)
        self.assertTrue(is_expired(old_nav, now=13.0))
        fresh_crit = SpeechJob(PRIORITY_CRITICAL, True, "b", "b", created_at=10.0)
        self.assertFalse(is_expired(fresh_crit, now=15.0))

        with tempfile.TemporaryDirectory() as td:
            spk = PriorityUrduSpeaker(cache_dir=Path(td), test_play_fn=mock_play)
            try:
                spk.enqueue("Crit 1", "Crit 1", priority=PRIORITY_CRITICAL, interrupt=True, signature="car:center")
                spk.enqueue("Crit 2", "Crit 2", priority=PRIORITY_CRITICAL, interrupt=True, signature="person:left")
                gate.set()
                time.sleep(0.4)
            finally:
                spk.stop()

        self.assertIn("car:center", played)
        self.assertIn("person:left", played)

    def test_start_muted_policy_and_deferred_planner_commit(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            spk = PriorityUrduSpeaker(cache_dir=Path(td), start_muted=True, test_play_fn=lambda j, c: True)
            try:
                sg = TemporalSceneGraph()
                planner = SceneGraphPlanner(scene_graph=sg)
                car = _track(1, "car", "center", (0.30, 0.25, 0.72, 0.90), height_history=[0.50, 0.58, 0.65])
                snap = sg.update([car], now_s=5.0)
                a1 = planner.evaluate(snap, now_s=5.0, defer_commit=True)
                self.assertTrue(a1.should_speak)
                # Muted speaker rejects enqueue -> planner MUST NOT commit cooldown!
                accepted = spk.enqueue(a1.roman_urdu, a1.urdu_tts, priority=a1.priority, interrupt=a1.interrupt)
                self.assertFalse(accepted)

                # Unmute -> next frame immediately speaks without false cooldown block!
                spk.set_muted(False)
                a2 = planner.evaluate(snap, now_s=5.2, defer_commit=True)
                self.assertTrue(a2.should_speak)
                self.assertTrue(spk.enqueue(a2.roman_urdu, a2.urdu_tts, priority=a2.priority, interrupt=a2.interrupt))
                planner.commit_pending()
            finally:
                spk.stop()

    def test_wide_box_overlapping_center_corridor_classified_center(self) -> None:
        cfg = ZoneConfig(left_boundary=0.35, right_boundary=0.65)
        # Box cx=0.30 (left of 0.35), yet spans [0.05, 0.55] -> covers 67% of center corridor!
        self.assertEqual(zone_from_box((0.05, 0.30, 0.55, 0.90), cfg), "center")
        # Pure left box [0.02, 0.30] -> stays left
        self.assertEqual(zone_from_box((0.02, 0.30, 0.30, 0.80), cfg), "left")

    def test_static_chair_never_classified_moving_and_ego_motion_conservative(self) -> None:
        sg = TemporalSceneGraph()
        # Chair growing rapidly because user walked toward it -> MUST stay blocking_stationary, NOT approaching_user!
        chair = _track(1, "chair", "center", (0.35, 0.42, 0.65, 0.85), height_history=[0.20, 0.28, 0.36, 0.43])
        snap = sg.update([chair], now_s=2.0)
        self.assertEqual(snap.nodes[0].motion_state, "blocking_stationary")
        self.assertFalse(any(e.relation == "approaching_user" for e in snap.edges))

        # Wearable ego_motion_uncertain=True suppresses assertive "aa rahi hai" phrasing
        planner = SceneGraphPlanner(scene_graph=sg, ego_motion_uncertain=True, calibrated_steps=False)
        car = _track(2, "car", "left", (0.05, 0.40, 0.30, 0.80), vx_per_s=0.20, height_history=[0.30, 0.35, 0.40])
        alert = planner.evaluate(sg.update([car], now_s=4.0), now_s=4.0)
        self.assertTrue(alert.should_speak)
        self.assertNotIn("aa rahi", alert.roman_urdu.lower())
        self.assertNotIn("guzar rahi", alert.roman_urdu.lower())
        self.assertNotIn("qadam", alert.roman_urdu.lower())

    def test_unverified_landmarks_never_claim_footpath_and_dark_frame_never_clears(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg, emit_path_cleared=True)

        # Unverified footpath directly ahead -> MUST emit generic obstacle caution, NOT "footpath hai"!
        fp = _track(1, "footpath", "center", (0.25, 0.50, 0.75, 0.92), conf=0.88, hits=3)
        a_fp = planner.evaluate(sg.update([fp], now_s=1.0), now_s=1.0)
        self.assertTrue(a_fp.should_speak)
        self.assertEqual(a_fp.roman_urdu, format_uncertain_obstacle_caution().roman_urdu)
        self.assertNotIn("footpath", a_fp.roman_urdu.lower())

        # Immediate person stop -> then dark/stale empty frame -> MUST NOT claim cleared!
        person = _track(2, "person", "center", (0.25, 0.10, 0.75, 0.95), conf=0.90, hits=3)
        a_stop = planner.evaluate(sg.update([person], now_s=2.0), now_s=2.0)
        self.assertEqual(a_stop.priority, PRIORITY_CRITICAL)

        empty_snap = sg.update([], now_s=10.0)
        a_dark = planner.evaluate(empty_snap, now_s=10.0, frame_valid_for_clear=False)
        self.assertFalse(a_dark.should_speak)

        # Even when valid, format_path_cleared uses non-assurance wording ("ehtiyat rakhein", never "safe")
        self.assertNotIn("hat gayi", format_path_cleared().roman_urdu.lower())
        self.assertIn("nazar nahi aa raha", format_path_cleared().roman_urdu.lower())

    def test_three_simultaneous_hazards_not_dropped(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)
        dets = [
            _track(1, "car", "left", (0.05, 0.45, 0.28, 0.72), conf=0.80, hits=3),
            _track(2, "person", "center", (0.42, 0.42, 0.58, 0.72), conf=0.82, hits=3),
            _track(3, "chair", "right", (0.70, 0.48, 0.92, 0.80), conf=0.80, hits=3),
        ]
        alert = planner.evaluate(sg.update(dets, now_s=1.0), now_s=1.0)
        self.assertTrue(alert.should_speak)
        self.assertEqual(len(alert.items), 3)

    def test_custom_vocabulary_rejects_non_world_model(self) -> None:
        class DummyStandardModel:
            names = {0: "person"}
            device = "cpu"

            def predict(self, **kwargs):
                class R:
                    boxes = []
                    names = {0: "person"}
                    speed = {}

                return [R()]

        det = YOLODetector(
            config=DetectionConfig(model_id="yolo11n.pt", vocabulary=("stairs", "footpath")),
            model=DummyStandardModel(),
            device="cpu",
        )
        with self.assertRaises(RuntimeError) as ctx:
            det.load()
        self.assertIn("set_classes", str(ctx.exception))

    def test_cli_missing_esp32_ip_fails_fast_with_exit_code_2(self) -> None:
        script = Path(__file__).resolve().parent.parent / "interface" / "live_dashboard.py"
        res = subprocess.run(
            [sys.executable, str(script), "--source", "esp32"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--ip", (res.stderr + res.stdout))

    def test_speech_mastering_boosts_volume_and_enforces_peak_cap(self) -> None:
        import numpy as np
        from audio.priority_speaker import SPEECH_PEAK_CAP, master_speech_pcm

        # Simulate quiet raw Piper speech (~-18 dBFS sine + transient spike)
        sr = 22050
        t = np.linspace(0.0, 0.8, int(sr * 0.8), dtype=np.float32)
        sig = 0.14 * np.sin(2.0 * np.pi * 240.0 * t)
        sig[1000:1010] = 0.99  # harsh transient spike like raw Piper
        pcm_in = np.clip(np.round(sig * 32767.0), -32768, 32767).astype(np.int16).tobytes()

        pcm_out, metrics = master_speech_pcm(pcm_in, sample_rate=sr)
        out_arr = np.frombuffer(pcm_out, dtype=np.int16).astype(np.float32) / 32768.0
        # Loud active speech (~-11 to -8.5 dBFS) AND strictly soft-capped <= SPEECH_PEAK_CAP!
        self.assertGreater(metrics["rms_dbfs"], -12.0)
        self.assertLessEqual(float(np.max(np.abs(out_arr))), SPEECH_PEAK_CAP + 0.01)
        self.assertGreater(metrics["duration_s"], 1.0)  # includes 0.03s lead + 0.30s tail

    def test_sentence_word_cap_enforced_by_priority(self) -> None:
        from audio.priority_speaker import PRIORITY_CRITICAL, PRIORITY_WARNING, cap_sentence_words

        long_crit = "Ruk jaiye bilkul aagay gaari aa rahi hai aur daayein taraf kursi aur baayein taraf log kharay hain."
        capped_crit = cap_sentence_words(long_crit, PRIORITY_CRITICAL)
        self.assertLessEqual(len(capped_crit.split()), 10)

        long_warn = " ".join(f"lafz{i}" for i in range(30))
        capped_warn = cap_sentence_words(long_warn, PRIORITY_WARNING)
        self.assertLessEqual(len(capped_warn.split()), 18)

    def test_priority_and_risk_score_deterministic_speech_sequence(self) -> None:
        import tempfile
        import threading
        import time
        from audio.priority_speaker import (
            PRIORITY_CRITICAL,
            PRIORITY_INFO,
            PRIORITY_NAVIGATION,
            PRIORITY_WARNING,
            PriorityUrduSpeaker,
        )

        played_order: list[str] = []
        gate = threading.Event()

        def mock_play(job, cancel_evt):
            if job.signature == "blocker":
                gate.wait(timeout=2.0)
                return not cancel_evt.is_set()
            played_order.append(job.signature)
            return True

        with tempfile.TemporaryDirectory() as td:
            sp = PriorityUrduSpeaker(
                cache_dir=Path(td),
                min_non_critical_gap_s=0.0,
                test_play_fn=mock_play,
            )
            # Hold worker with an active P0 blocker while queuing mixed priorities & risks
            sp.enqueue("Hold", "Hold", priority=PRIORITY_CRITICAL, signature="blocker", risk_score=100.0)
            time.sleep(0.05)
            sp.enqueue("Info item", "Info", priority=PRIORITY_INFO, signature="p3_info", risk_score=10.0)
            sp.enqueue("Nav item", "Nav", priority=PRIORITY_NAVIGATION, signature="p2_nav", risk_score=40.0)
            sp.enqueue("Warn item", "Warn", priority=PRIORITY_WARNING, signature="p1_warn", risk_score=70.0)
            sp.enqueue("Crit lower", "Crit low", priority=PRIORITY_CRITICAL, signature="p0_low_risk", risk_score=80.0)
            sp.enqueue("Crit highest", "Crit high", priority=PRIORITY_CRITICAL, signature="p0_high_risk", risk_score=100.0)
            gate.set()

            deadline = time.monotonic() + 3.0
            while len(played_order) < 3 and time.monotonic() < deadline:
                time.sleep(0.03)
            sp.stop()

        # Higher-risk P0 MUST play before lower-risk P0, and both before P1 WARNING!
        self.assertGreaterEqual(len(played_order), 3)
        self.assertEqual(played_order[0], "p0_high_risk")
        self.assertEqual(played_order[1], "p0_low_risk")
        self.assertEqual(played_order[2], "p1_warn")

    def test_multi_object_sequence_orders_center_left_right_and_concise_companions(self) -> None:
        from audio.urdu_navigator_tts import (
            UrduSpeechText,
            compose_warning_with_companions,
            sort_entries_for_speech,
        )

        raw_entries = [
            ("chair", "right", 1, "near", None, True),
            ("person", "left", 1, "near", None, True),
            ("car", "center", 1, "immediate", None, True),
        ]
        ordered = sort_entries_for_speech(raw_entries)
        self.assertEqual([e[1] for e in ordered], ["center", "left", "right"])

        primary = UrduSpeechText("Seedha aagay shakhs qareeb hai, ahista chalein.", "سیدھا آگے شخص قریب ہے، آہستہ چلیں۔")
        combined = compose_warning_with_companions(primary, raw_entries[:2], max_companions=2)
        self.assertTrue(combined.roman_urdu.startswith("Seedha aagay shakhs"))
        # Left comes before right deterministically
        self.assertLess(combined.roman_urdu.lower().find("baayein"), combined.roman_urdu.lower().find("daayein"))


if __name__ == "__main__":
    unittest.main()
