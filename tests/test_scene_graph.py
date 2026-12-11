"""Unit tests for the Temporal Scene Graph and SceneGraphPlanner."""

from __future__ import annotations

import unittest

from detection.object_tracker import TrackedObject
from intelligence.navigation_planner import PRIORITY_CRITICAL, PRIORITY_WARNING
from intelligence.scene_graph import SceneGraphPlanner, TemporalSceneGraph


def _track(
    tid: int,
    label: str,
    zone: str,
    box: tuple[float, float, float, float],
    conf: float = 0.78,
    hits: int = 3,
    vx: float = 0.0,
    vy: float = 0.0,
    height_history: list[float] | None = None,
    stationary_frames: int = 0,
) -> TrackedObject:
    x1, y1, x2, y2 = box
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    area = max(0.0, (x2 - x1) * (y2 - y1))
    hh = height_history if height_history is not None else [max(0.01, y2 - y1)]
    return TrackedObject(
        track_id=tid,
        label=label,
        box_norm=box,
        confidence=conf,
        cx=cx,
        cy=cy,
        area=area,
        zone=zone,
        hits=hits,
        missed=0,
        height_history=hh,
        vx=vx,
        vy=vy,
        stationary_frames=stationary_frames,
    )


class TestTemporalSceneGraph(unittest.TestCase):
    def test_graph_builds_motion_spatial_and_object_edges(self) -> None:
        sg = TemporalSceneGraph()
        # Approaching car in center + person crossing from left near the car
        t_car = _track(
            1,
            "car",
            "center",
            (0.35, 0.40, 0.65, 0.85),
            height_history=[0.28, 0.30, 0.38, 0.45],
        )
        t_person = _track(
            2,
            "person",
            "left",
            (0.24, 0.42, 0.42, 0.82),
            vx=0.04,
            height_history=[0.38, 0.39, 0.40],
        )
        snap = sg.update([t_car, t_person], now_s=1.0)
        rels = {(e.source, e.relation, e.target) for e in snap.edges}

        self.assertIn(("obj_1", "blocking_path", "walking_path"), rels)
        self.assertIn(("obj_1", "approaching_user", "user"), rels)
        self.assertIn(("obj_2", "left_of_path", "walking_path"), rels)
        self.assertIn(("obj_2", "crossing_path", "walking_path"), rels)
        self.assertIn(("obj_1", "near_object", "obj_2"), rels)
        self.assertEqual(snap.top_risk_node_id, 1)

    def test_receding_vehicle_is_suppressed(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)

        # Car shrinking rapidly (moving away) on left side
        receding_car = _track(
            10,
            "car",
            "left",
            (0.05, 0.45, 0.28, 0.68),
            vx=-0.04,
            height_history=[0.42, 0.38, 0.30, 0.23],
        )
        snap = sg.update([receding_car], now_s=5.0)
        self.assertEqual(snap.nodes[0].motion_state, "moving_away")
        alert = planner.evaluate(snap, now_s=5.0)
        self.assertFalse(alert.should_speak)

    def test_post_stop_band_downgrade_does_not_spam_slow_or_far(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)

        # t=5.0s: immediate center car -> CRITICAL STOP
        car_stop = _track(
            11,
            "car",
            "center",
            (0.30, 0.25, 0.72, 0.90),
            height_history=[0.42, 0.50, 0.58, 0.65],
        )
        a1 = planner.evaluate(sg.update([car_stop], now_s=5.0), now_s=5.0)
        self.assertTrue(a1.should_speak)
        self.assertEqual(a1.priority, PRIORITY_CRITICAL)
        self.assertTrue(a1.interrupt)

        # t=5.5s: same car now slightly smaller (band immediate -> near): MUST NOT re-announce slow!
        car_passing = _track(
            11,
            "car",
            "center",
            (0.32, 0.40, 0.68, 0.80),
            height_history=[0.50, 0.48, 0.44, 0.40],
        )
        a2 = planner.evaluate(sg.update([car_passing], now_s=5.5), now_s=5.5)
        self.assertFalse(a2.should_speak)

    def test_crossing_car_generates_natural_feminine_urdu(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)

        car_cross = _track(
            12,
            "car",
            "left",
            (0.10, 0.40, 0.35, 0.80),
            vx=0.05,
            height_history=[0.38, 0.39, 0.40],
        )
        snap = sg.update([car_cross], now_s=2.0)
        alert = planner.evaluate(snap, now_s=2.0)
        self.assertTrue(alert.should_speak)
        self.assertEqual(alert.priority, PRIORITY_WARNING)
        self.assertIn("Baayein se gaari guzar rahi hai", alert.roman_urdu)

    def test_low_conf_small_hallucination_rejected(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)

        fake_phone = _track(
            13,
            "cell phone",
            "left",
            (0.10, 0.50, 0.28, 0.72),
            conf=0.36,  # below HIGH_CONF_SMALL_CLASSES threshold (0.42)
            hits=3,
        )
        alert = planner.evaluate(sg.update([fake_phone], now_s=3.0), now_s=3.0)
        self.assertFalse(alert.should_speak)

    def test_close_indoor_small_and_medium_objects_are_announced(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg)

        # Bottle on a desk directly ahead (medium/near) -> MUST be announced!
        bottle = _track(14, "bottle", "center", (0.44, 0.55, 0.54, 0.76), conf=0.52, hits=2)
        alert = planner.evaluate(sg.update([bottle], now_s=1.0), now_s=1.0)
        self.assertTrue(alert.should_speak)
        self.assertIn("botal", alert.roman_urdu)

        # Laptop near right side -> MUST be announced!
        laptop = _track(15, "laptop", "right", (0.68, 0.45, 0.90, 0.72), conf=0.45, hits=2)
        alert2 = planner.evaluate(sg.update([laptop], now_s=5.0), now_s=5.0)
        self.assertTrue(alert2.should_speak)
        self.assertIn("laptop", alert2.roman_urdu)

    def test_danger_outranks_higher_confidence_secondary_object(self) -> None:
        sg = TemporalSceneGraph()
        bottle = _track(1, "bottle", "right", (0.72, 0.55, 0.82, 0.76), conf=0.96, hits=5)
        approaching_car = _track(
            2,
            "car",
            "center",
            (0.35, 0.42, 0.65, 0.84),
            conf=0.62,
            hits=3,
            height_history=[0.28, 0.32, 0.38, 0.42],
        )
        snap = sg.update([bottle, approaching_car], now_s=4.0)
        self.assertEqual(snap.top_risk_node_id, 2)
        self.assertGreater(snap.nodes[0].risk_score, snap.nodes[1].risk_score + 30.0)

    def test_warning_includes_simultaneous_companion_hazards_in_priority_order(self) -> None:
        sg = TemporalSceneGraph()
        planner = SceneGraphPlanner(scene_graph=sg, calibrated_steps=False)

        # Simultaneous 3-object WARNING frame: center near person + right near chair + left near person
        center_person = _track(20, "person", "center", (0.37, 0.25, 0.63, 0.78), conf=0.90, hits=3)
        right_chair = _track(21, "chair", "right", (0.70, 0.42, 0.94, 0.82), conf=0.82, hits=3)
        left_person = _track(22, "person", "left", (0.05, 0.28, 0.26, 0.76), conf=0.87, hits=3)

        snap = sg.update([center_person, right_chair, left_person], now_s=3.0, direction_calibrated=True)
        alert = planner.evaluate(snap, now_s=3.0, frame_valid_for_clear=True)
        self.assertTrue(alert.should_speak)
        self.assertEqual(alert.priority, PRIORITY_WARNING)
        # Primary center hazard leads, followed by companion hazards (up to 3 items total)
        self.assertTrue(alert.roman_urdu.startswith("Samne paas banda"))
        self.assertIn("kursi", alert.roman_urdu)
        self.assertIn("baayein", alert.roman_urdu.lower())
        self.assertEqual(len(alert.items), 3)


if __name__ == "__main__":
    unittest.main()
