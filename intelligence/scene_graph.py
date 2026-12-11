"""Temporal Scene Graph & Risk-Aware Navigation Planner for BlindAssist.

Instead of treating each bounding box as an isolated frame-by-frame event, this
module builds a lightweight temporal scene graph at every frame:

- Nodes (`SceneNode`): Persistent tracked objects with position, horizontal zone,
  smoothed velocity `(vx, vy)`, relative height growth rate, approximate step
  band (`qadam`, explicitly `is_estimate=True`), persistence, detection history,
  announcement history, and context-aware safety risk score (`0..100`).
- Edges (`SceneEdge`): Explicit semantic & motion relationships to the user's
  walking corridor (`blocking_path`, `approaching_user`, `crossing_path`,
  `moving_away`, `left_of_path`, `right_of_path`) and between nearby objects
  (`near_object`).
- `SceneGraphPlanner`: Prioritizes true danger and path relevance (never raw
  confidence), suppresses receding (`moving_away`) objects and low-risk side
  clutter, prevents back-to-back chatter, and produces concise motion-aware
  Roman Urdu + Piper-tuned Urdu guidance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from audio.urdu_navigator_tts import (
    compose_warning_with_companions,
    format_multi_object_navigation,
    format_path_cleared,
    format_scene_graph_guidance,
    format_uncertain_obstacle_caution,
)
from detection.object_tracker import TrackedObject
from intelligence.distance_estimator import ProximityEstimate, estimate_proximity
from intelligence.navigation_planner import (
    BAND_RANK,
    IGNORED_WALKING_CLASSES,
    IMMEDIATE_DANGER_CLASSES,
    NavigationAlert,
    PRIORITY_CRITICAL,
    PRIORITY_INFO,
    PRIORITY_NAVIGATION,
    PRIORITY_WARNING,
    ZONE_RANK,
    safety_tier,
)

# Everyday indoor small objects: require moderate confidence (prevents outdoor noise
# while genuinely catching real bottles, cups, phones, laptops, books, bags on desks!)
HIGH_CONF_SMALL_CLASSES = {
    "cell phone",
    "mobile phone",
    "bottle",
    "cup",
    "bowl",
    "book",
    "handbag",
    "umbrella",
}
STRICT_ANIMAL_CLASSES = {"dog", "cat"}

VEHICLE_CLASSES = {"car", "rickshaw", "motorcycle", "bicycle", "bus", "truck", "cart"}

# Only real moving agents may be classified as approaching/crossing/moving_away.
# Static furniture/walls/doors MUST NEVER be spoken as "aa rahi hai" when the user walks!
MOVER_CLASSES = {
    "person",
    "car",
    "rickshaw",
    "motorcycle",
    "bicycle",
    "bus",
    "truck",
    "cart",
    "dog",
    "cat",
    "cow",
}

# Landmarks that require independent validation before claiming factual presence.
# Unverified detections fall back to cautious obstacle language (never "footpath hai"!).
UNVERIFIED_LANDMARKS = {
    "footpath",
    "footpath edge",
    "curb",
    "crossing",
    "stairs",
    "pothole",
    "door",
    "wall",
}


@dataclass
class SceneNode:
    """Persistent graph node representing a tracked real-world object."""

    node_id: int
    label: str
    tier: int
    zone: str
    cx: float
    cy: float
    box_norm: Tuple[float, float, float, float]
    vx: float
    vy: float
    height_growth: float
    band: str
    estimated_steps: Optional[int]
    approaching: bool
    stationary: bool
    confidence: float
    hits: int
    missed: int
    direction_confident: bool
    motion_state: str  # approaching_user | crossing_path | moving_away | blocking_stationary | parallel_side
    risk_score: float
    first_seen_s: float
    last_seen_s: float
    last_announced_at: Optional[float] = None
    last_announced_band: Optional[str] = None
    last_announced_stage: str = ""
    announcement_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.node_id,
            "label": self.label,
            "tier": self.tier,
            "zone": self.zone,
            "cx": round(self.cx, 3),
            "cy": round(self.cy, 3),
            "vx": round(self.vx, 4),
            "vy": round(self.vy, 4),
            "height_growth": round(self.height_growth, 3),
            "band": self.band,
            "steps": self.estimated_steps,
            "motion_state": self.motion_state,
            "risk_score": round(self.risk_score, 1),
            "conf": round(self.confidence, 2),
            "hits": self.hits,
            "announced": self.announcement_count,
        }


@dataclass(frozen=True)
class SceneEdge:
    """Directed spatial or motion relationship in the temporal scene graph."""

    source: str  # e.g. "obj_3"
    relation: str  # blocking_path | approaching_user | crossing_path | moving_away | left_of_path | right_of_path | near_object
    target: str  # "walking_path" | "user" | "obj_5"
    weight: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "relation": self.relation,
            "target": self.target,
            "weight": round(self.weight, 2),
        }


@dataclass
class SceneGraphSnapshot:
    """Serializable snapshot of the Temporal Scene Graph at one timestamp."""

    timestamp_s: float
    nodes: List[SceneNode] = field(default_factory=list)
    edges: List[SceneEdge] = field(default_factory=list)
    top_risk_node_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp_s": round(self.timestamp_s, 2),
            "top_risk_node_id": self.top_risk_node_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
        }


def _compute_height_growth(height_history: List[float]) -> float:
    """Relative height change across recent frames (+ growing/approaching, - shrinking/receding)."""
    if len(height_history) < 3:
        return 0.0
    early = sum(height_history[:2]) / 2.0
    recent = sum(height_history[-2:]) / 2.0
    if early <= 0.01:
        return 0.0
    return (recent - early) / early


def _classify_motion_and_edges(
    track: TrackedObject,
    prox: ProximityEstimate,
    height_growth: float,
) -> Tuple[str, List[SceneEdge]]:
    """Infer semantic motion state and explicit graph edges relative to user & walking path.

    - Strictly restricts motion labels (`approaching_user`, `crossing_path`, `moving_away`)
      to `MOVER_CLASSES` so static objects (chair, table, wall) are never called moving.
    - Uses dt-normalized velocity (`vx_per_s`, normalized to 1/sec) so behavior stays
      consistent even when live FPS fluctuates.
    """
    src = f"obj_{track.track_id}"
    edges: List[SceneEdge] = []

    lbl = track.label.strip().lower()
    is_mover = lbl in MOVER_CLASSES

    vx_frame = float(getattr(track, "vx", 0.0))
    vx_s = float(getattr(track, "vx_per_s", 0.0))
    # Fallback to ~4 FPS equivalent if caller populated per-frame vx directly in tests
    if vx_s == 0.0 and vx_frame != 0.0:
        vx_s = vx_frame * 4.0

    zone = track.zone

    # Spatial relation to the walking path
    if zone == "center":
        if prox.band in ("immediate", "near", "medium"):
            edges.append(SceneEdge(src, "blocking_path", "walking_path", weight=1.0 if prox.band in ("immediate", "near") else 0.6))
    elif zone == "left":
        edges.append(SceneEdge(src, "left_of_path", "walking_path", weight=0.5))
    else:
        edges.append(SceneEdge(src, "right_of_path", "walking_path", weight=0.5))

    # Motion relation detection (per-second thresholds; strictly gated to MOVER_CLASSES)
    heading_into_path = (zone == "left" and vx_s >= 0.088) or (zone == "right" and vx_s <= -0.088)
    heading_out_of_path = (zone == "left" and vx_s <= -0.080) or (zone == "right" and vx_s >= 0.080)
    strong_lateral_in_center = (zone == "center" and abs(vx_s) >= 0.18)

    is_receding = is_mover and (
        (height_growth <= -0.08) or (heading_out_of_path and height_growth <= 0.03)
    )
    is_approaching = is_mover and (prox.approaching or height_growth >= 0.09)
    is_crossing = is_mover and (heading_into_path or strong_lateral_in_center)

    if is_receding and not (zone == "center" and prox.band in ("immediate", "near")):
        edges.append(SceneEdge(src, "moving_away", "user", weight=min(1.0, abs(height_growth) + abs(vx_s) * 1.25)))
        motion_state = "moving_away"
    elif is_approaching:
        edges.append(SceneEdge(src, "approaching_user", "user", weight=min(1.0, max(0.5, height_growth * 3.0))))
        if is_crossing:
            edges.append(SceneEdge(src, "crossing_path", "walking_path", weight=min(1.0, abs(vx_s) * 2.5)))
        motion_state = "approaching_user"
    elif is_crossing:
        edges.append(SceneEdge(src, "crossing_path", "walking_path", weight=min(1.0, abs(vx_s) * 2.5)))
        motion_state = "crossing_path"
    elif zone == "center":
        motion_state = "blocking_stationary"
    else:
        motion_state = "parallel_side"

    return motion_state, edges


def _compute_risk_score(
    label: str,
    tier: int,
    zone: str,
    prox: ProximityEstimate,
    motion_state: str,
    hits: int,
    confidence: float,
) -> float:
    """Compute context-aware safety risk score (0..100).

    Explicitly prioritizes walking-path danger and motion trajectory,
    NEVER equating raw detector confidence with real-world danger.
    """
    # 1. Base risk by real-world safety tier
    tier_base = {0: 42.0, 1: 32.0, 2: 26.0, 3: 20.0}.get(tier, 8.0)

    # 2. Proximity multiplier/addition
    prox_pts = {"immediate": 38.0, "near": 24.0, "medium": 12.0, "far": 0.0}.get(prox.band, 0.0)

    # 3. Walking-path relevance
    zone_pts = 18.0 if zone == "center" else 6.0

    # 4. Motion trajectory adjustment (huge safety & noise-reduction signal!)
    if motion_state == "approaching_user":
        motion_pts = 18.0
    elif motion_state == "crossing_path":
        motion_pts = 15.0 if label in VEHICLE_CLASSES else 10.0
    elif motion_state == "blocking_stationary":
        motion_pts = 8.0
    elif motion_state == "moving_away":
        # Leaving objects are dramatically lower risk unless literally right in center path
        motion_pts = -35.0 if not (zone == "center" and prox.band == "immediate") else -10.0
    else:
        # Parallel side object: moderate damping (still announces close indoor items!)
        motion_pts = -4.0

    # 5. Persistence & plausibility damping (prevents 1-2 frame false-positive spikes)
    persist_pts = 4.0 if hits >= 3 else (0.0 if hits == 2 else -20.0)
    if label in STRICT_ANIMAL_CLASSES and confidence < 0.52:
        persist_pts -= 25.0
    elif label in HIGH_CONF_SMALL_CLASSES and confidence < 0.40:
        persist_pts -= 20.0
    if zone != "center" and label not in VEHICLE_CLASSES and tier == 0 and hits < 3:
        # Side-zone animal/knife flicker must be persistent before escalating
        persist_pts -= 20.0

    score = tier_base + prox_pts + zone_pts + motion_pts + persist_pts
    return max(0.0, min(100.0, score))


class TemporalSceneGraph:
    """Maintains persistent object nodes, semantic edges, and announcement history over time."""

    def __init__(self, expiry_s: float = 12.0) -> None:
        self.expiry_s = expiry_s
        self._node_memory: Dict[int, SceneNode] = {}

    def reset(self) -> None:
        self._node_memory.clear()

    def mark_announced(self, node_id: int, now_s: float, band: str, stage: str) -> None:
        node = self._node_memory.get(node_id)
        if node is not None:
            node.last_announced_at = now_s
            node.last_announced_band = band
            node.last_announced_stage = stage
            node.announcement_count += 1

    def update(
        self,
        tracks: List[TrackedObject],
        now_s: float,
        direction_calibrated: bool = True,
    ) -> SceneGraphSnapshot:
        """Rebuild active scene graph snapshot from latest tracks while preserving temporal memory."""
        active_nodes: List[SceneNode] = []
        edges: List[SceneEdge] = []

        for t in tracks:
            if t.missed > 2:
                continue
            lbl = t.label.strip().lower()
            if lbl in IGNORED_WALKING_CLASSES:
                continue

            prox = estimate_proximity(
                label=lbl,
                box_norm=t.box_norm,
                height_history=t.height_history,
                stationary_frames=t.stationary_frames,
            )
            tier = safety_tier(lbl)
            box_w = float(t.box_norm[2] - t.box_norm[0])
            dir_conf = direction_calibrated and (box_w < 0.85)
            h_growth = _compute_height_growth(t.height_history)
            motion_state, obj_edges = _classify_motion_and_edges(t, prox, h_growth)
            risk = _compute_risk_score(lbl, tier, t.zone, prox, motion_state, t.hits, t.confidence)

            prev = self._node_memory.get(t.track_id)
            node = SceneNode(
                node_id=t.track_id,
                label=lbl,
                tier=tier,
                zone=t.zone,
                cx=float(t.cx),
                cy=float(t.cy),
                box_norm=t.box_norm,
                vx=float(getattr(t, "vx", 0.0)),
                vy=float(getattr(t, "vy", 0.0)),
                height_growth=h_growth,
                band=prox.band,
                estimated_steps=prox.estimated_steps,
                approaching=prox.approaching,
                stationary=prox.stationary,
                confidence=float(t.confidence),
                hits=int(t.hits),
                missed=int(t.missed),
                direction_confident=dir_conf,
                motion_state=motion_state,
                risk_score=risk,
                first_seen_s=prev.first_seen_s if prev else now_s,
                last_seen_s=now_s,
                last_announced_at=prev.last_announced_at if prev else None,
                last_announced_band=prev.last_announced_band if prev else None,
                last_announced_stage=prev.last_announced_stage if prev else "",
                announcement_count=prev.announcement_count if prev else 0,
            )
            self._node_memory[t.track_id] = node
            active_nodes.append(node)
            edges.extend(obj_edges)

        # Object-to-object proximity edges (`near_object`) for scene grouping
        for i in range(len(active_nodes)):
            for j in range(i + 1, len(active_nodes)):
                a, b = active_nodes[i], active_nodes[j]
                dist = math.hypot(a.cx - b.cx, a.cy - b.cy)
                if dist <= 0.18:
                    edges.append(
                        SceneEdge(
                            source=f"obj_{a.node_id}",
                            relation="near_object",
                            target=f"obj_{b.node_id}",
                            weight=round(max(0.1, 1.0 - dist / 0.18), 2),
                        )
                    )

        # Prune expired node memory
        self._node_memory = {
            nid: n for nid, n in self._node_memory.items() if (now_s - n.last_seen_s) <= self.expiry_s
        }

        active_nodes.sort(key=lambda n: (-n.risk_score, BAND_RANK[n.band], n.tier))
        top_id = active_nodes[0].node_id if active_nodes else None
        return SceneGraphSnapshot(
            timestamp_s=now_s,
            nodes=active_nodes,
            edges=edges,
            top_risk_node_id=top_id,
        )


class SceneGraphPlanner:
    """Decision & prioritization engine powered by the Temporal Scene Graph.

    Key engineering improvements over baseline NavigationPlanner:
    1. Suppresses `moving_away` objects and band downgrades (never announces a
       receding car/person right after it passes!).
    2. Uses risk scores + persistence instead of raw confidence or box size.
    3. Protects the blind listener from audio overload via risk gating and
       calmer inter-announcement spacing (while allowing immediate CRITICAL
       interruption when true danger appears).
    """

    def __init__(
        self,
        scene_graph: Optional[TemporalSceneGraph] = None,
        min_confirmed_hits: int = 2,
        conf_floor: float = 0.30,
        uncertain_conf_floor: float = 0.22,
        same_track_cooldown_s: float = 9.0,
        same_class_zone_cooldown_s: float = 7.0,
        critical_approaching_reminder_s: float = 5.5,
        min_gap_non_critical_s: float = 3.0,
        clear_after_empty_s: float = 4.0,
        calibrated_steps: bool = False,
        ego_motion_uncertain: bool = False,
        verified_landmarks: Optional[set[str]] = None,
        emit_path_cleared: bool = False,
    ) -> None:
        self.scene_graph = scene_graph or TemporalSceneGraph()
        self.min_confirmed_hits = min_confirmed_hits
        self.conf_floor = conf_floor
        self.uncertain_conf_floor = uncertain_conf_floor
        self.same_track_cooldown_s = same_track_cooldown_s
        self.same_class_zone_cooldown_s = same_class_zone_cooldown_s
        self.critical_approaching_reminder_s = critical_approaching_reminder_s
        self.min_gap_non_critical_s = min_gap_non_critical_s
        self.clear_after_empty_s = clear_after_empty_s
        self.calibrated_steps = bool(calibrated_steps)
        self.ego_motion_uncertain = bool(ego_motion_uncertain)
        self.verified_landmarks: set[str] = {s.lower() for s in (verified_landmarks or set())}
        self.emit_path_cleared = bool(emit_path_cleared)

        self._class_zone_last: Dict[Tuple[str, str], Tuple[float, str, str]] = {}  # (ts, band, stage)
        self._last_any_spoken_at: float = -1e9
        self._last_confirmed_center_at: float = -1e9
        self._active_center_stop: Optional[Tuple[str, float]] = None
        self._last_uncertain_at: float = -1e9
        self._last_cleared_at: float = -1e9
        self._pending_commit: Optional[Dict[str, Any]] = None

    def reset(self) -> None:
        self.scene_graph.reset()
        self._class_zone_last.clear()
        self._last_any_spoken_at = -1e9
        self._last_confirmed_center_at = -1e9
        self._active_center_stop = None
        self._last_uncertain_at = -1e9
        self._last_cleared_at = -1e9
        self._pending_commit = None

    def commit_pending(self) -> None:
        """Commit deferred cooldown/announcement state ONLY after audio enqueue succeeds."""
        pc = self._pending_commit
        self._pending_commit = None
        if not pc:
            return
        now_s = pc["now_s"]
        kind = pc["kind"]
        self._last_any_spoken_at = now_s
        if kind == "cleared":
            self._active_center_stop = None
            self._last_cleared_at = now_s
        elif kind == "uncertain":
            self._last_uncertain_at = now_s
        elif kind == "nodes":
            for nid, lbl, zone, band, stage in pc["nodes"]:
                self.scene_graph.mark_announced(nid, now_s, band, stage)
                self._class_zone_last[(lbl, zone)] = (now_s, band, stage)
                if zone == "center":
                    self._last_confirmed_center_at = now_s
                    if stage == "stop":
                        self._active_center_stop = (lbl, now_s)

    def _effective_steps(self, node: SceneNode) -> Optional[int]:
        """Return step count ONLY when calibrated step estimation is explicitly enabled."""
        return node.estimated_steps if self.calibrated_steps else None

    def _effective_motion(self, node: SceneNode) -> str:
        """Use conservative static phrasing when wearable camera ego-motion is unmeasured."""
        if self.ego_motion_uncertain and node.motion_state in ("approaching_user", "crossing_path"):
            return "blocking_stationary" if node.zone == "center" else "parallel_side"
        return node.motion_state

    def _is_risk_escalation(self, prev_band: Optional[str], new_band: str, prev_stage: str, new_stage: str) -> bool:
        """True ONLY when danger is getting closer or stage escalates (never on receding downgrade!)."""
        if prev_band is None:
            return True
        stage_order = {"": 0, "standard": 1, "slow": 2, "stop": 3, "step_up": 3}
        if stage_order.get(new_stage, 1) > stage_order.get(prev_stage, 0):
            return True
        if BAND_RANK[new_band] < BAND_RANK[prev_band]:
            return True
        return False

    def evaluate(
        self,
        snapshot: SceneGraphSnapshot,
        now_s: float,
        frame_valid_for_clear: bool = True,
        defer_commit: bool = False,
    ) -> NavigationAlert:
        """Evaluate a SceneGraphSnapshot and return a prioritized NavigationAlert.

        - When `frame_valid_for_clear=False` (dark/covered lens, stale frame, inference error),
          NEVER emits a path-cleared / no-obstacle assurance!
        - When `defer_commit=True`, callers MUST invoke `commit_pending()` only if `speaker.enqueue()`
          accepts the alert so rejected/muted alerts do not consume cooldowns.
        """
        self._pending_commit = None
        # Expire old class-zone states (>18s)
        self._class_zone_last = {
            k: v for k, v in self._class_zone_last.items() if (now_s - v[0]) < 18.0
        }

        # Check whether a previously blocking center obstacle is no longer seen
        center_blocking = any(
            n.zone == "center" and n.band in ("immediate", "near", "medium")
            for n in snapshot.nodes
        )
        if self._active_center_stop is not None:
            stop_lbl, last_seen = self._active_center_stop
            if center_blocking:
                self._active_center_stop = (stop_lbl, now_s)
            elif frame_valid_for_clear and (now_s - last_seen) >= self.clear_after_empty_s:
                if not self.emit_path_cleared:
                    # Safe default: clear internal stop lock silently without claiming path is safe!
                    self._active_center_stop = None
                elif (now_s - self._last_cleared_at) >= 6.0:
                    msg = format_path_cleared()
                    self._pending_commit = {"kind": "cleared", "now_s": now_s}
                    if not defer_commit:
                        self.commit_pending()
                    return NavigationAlert(
                        should_speak=True,
                        priority=PRIORITY_INFO,
                        interrupt=False,
                        roman_urdu=msg.roman_urdu,
                        urdu_tts=msg.urdu_tts,
                        reason="obstacle_no_longer_visible",
                        signature="path_no_obstacle_visible",
                    )

        confirmed = [n for n in snapshot.nodes if n.hits >= self.min_confirmed_hits]
        if not confirmed:
            return NavigationAlert(False, PRIORITY_INFO, False, "", "", "no_confirmed_nodes")

        # Separate reliable nodes vs uncertain/unverified close center nodes
        reliable: List[SceneNode] = []
        uncertain_center: Optional[SceneNode] = None

        for n in confirmed:
            # Gate unverified landmarks (footpath, stairs, curb, pothole, crossing, door, wall):
            # NEVER claim factual landmark presence unless explicitly verified!
            if n.label in UNVERIFIED_LANDMARKS and n.label not in self.verified_landmarks:
                if n.zone == "center" and n.band in ("immediate", "near"):
                    if uncertain_center is None or n.risk_score > uncertain_center.risk_score:
                        uncertain_center = n
                continue

            if n.label in STRICT_ANIMAL_CLASSES:
                min_c = max(0.52, self.conf_floor)
            elif n.label in HIGH_CONF_SMALL_CLASSES:
                min_c = max(0.42, self.conf_floor)
            else:
                min_c = self.conf_floor
            if n.zone == "center" and self.uncertain_conf_floor <= n.confidence < min_c and n.band in ("immediate", "near"):
                if uncertain_center is None or n.risk_score > uncertain_center.risk_score:
                    uncertain_center = n
                continue
            if n.confidence < min_c:
                continue
            if n.tier >= 3 and not (
                n.band in ("immediate", "near") or (n.zone == "center" and n.band == "medium")
            ):
                continue
            # Suppress receding side objects, NEVER suppress an object still blocking the center path!
            if n.motion_state == "moving_away" and not (n.zone == "center" and n.band in ("immediate", "near")):
                continue
            reliable.append(n)

        # 1. CRITICAL STOP check (risk >= 80, immediate center hazard or immediate approaching/crossing vehicle)
        critical_nodes = [
            n
            for n in reliable
            if (
                (n.zone == "center" and n.band == "immediate" and n.tier <= 1 and n.risk_score >= 76.0)
                or (
                    n.zone != "center"
                    and n.band == "immediate"
                    and n.label in VEHICLE_CLASSES
                    and n.motion_state in ("approaching_user", "crossing_path")
                    and n.risk_score >= 78.0
                )
            )
        ]

        if critical_nodes:
            top = max(critical_nodes, key=lambda n: (n.risk_score, -BAND_RANK[n.band], n.zone == "center"))
            stage = "stop"
            if top.label in {"footpath", "curb", "footpath edge"} and top.last_announced_stage == "stop" and top.stationary:
                stage = "step_up"

            cz_key = (top.label, top.zone)
            prev_cz = self._class_zone_last.get(cz_key)
            # Same tracked object crossing left->center within 2.5s of its own STOP:
            # do not cut off the active stop warning mid-sentence!
            if (
                top.last_announced_stage == stage
                and top.last_announced_at is not None
                and (now_s - top.last_announced_at) < 2.5
            ):
                return NavigationAlert(False, PRIORITY_CRITICAL, False, "", "", "same_track_stop_debounce")

            already_stopped = (
                (top.last_announced_stage == stage and top.last_announced_at is not None)
                or (prev_cz is not None and prev_cz[2] == stage and (now_s - prev_cz[0]) < self.critical_approaching_reminder_s)
            )
            if already_stopped:
                if top.stationary or not top.approaching:
                    return NavigationAlert(False, PRIORITY_CRITICAL, False, "", "", "stopped_no_repeat")
                if top.last_announced_at is not None and (now_s - top.last_announced_at) < self.critical_approaching_reminder_s:
                    return NavigationAlert(False, PRIORITY_CRITICAL, False, "", "", "critical_cooldown")

            msg = format_scene_graph_guidance(
                label=top.label,
                zone=top.zone,
                band=top.band,
                estimated_steps=self._effective_steps(top),
                motion_state=self._effective_motion(top),
                stage=stage,
                direction_confident=top.direction_confident,
            )
            self._pending_commit = {
                "kind": "nodes",
                "now_s": now_s,
                "nodes": [(top.node_id, top.label, top.zone, top.band, stage)],
            }
            if not defer_commit:
                self.commit_pending()

            return NavigationAlert(
                should_speak=True,
                priority=PRIORITY_CRITICAL,
                interrupt=True,
                roman_urdu=msg.roman_urdu,
                urdu_tts=msg.urdu_tts,
                reason=f"sg_critical_{top.motion_state}",
                signature=f"{top.label}:{top.zone}:{top.band}:{stage}",
                items=[top.to_dict()],
                risk_score=round(float(top.risk_score), 1),
            )

        # 2. Uncertain/unverified close center obstacle caution (ONLY if no recent confirmed center alert!)
        if not reliable and uncertain_center is not None:
            if (
                (now_s - self._last_uncertain_at) >= self.same_track_cooldown_s
                and (now_s - self._last_confirmed_center_at) >= 5.0
                and not uncertain_center.stationary
            ):
                msg = format_uncertain_obstacle_caution()
                self._pending_commit = {"kind": "uncertain", "now_s": now_s}
                if not defer_commit:
                    self.commit_pending()
                return NavigationAlert(
                    should_speak=True,
                    priority=PRIORITY_WARNING,
                    interrupt=False,
                    roman_urdu=msg.roman_urdu,
                    urdu_tts=msg.urdu_tts,
                    reason="sg_uncertain_center",
                    signature=f"uncertain:center:{uncertain_center.band}",
                    items=[uncertain_center.to_dict()],
                    risk_score=round(float(uncertain_center.risk_score), 1),
                )
            return NavigationAlert(False, PRIORITY_WARNING, False, "", "", "uncertain_suppressed")

        if not reliable:
            return NavigationAlert(False, PRIORITY_INFO, False, "", "", "no_actionable_nodes")

        # 3. WARNING: approaching or crossing hazard (risk >= 58)
        warning_nodes = [
            n
            for n in reliable
            if n.risk_score >= 58.0
            and n.tier <= 2
            and (
                (n.zone == "center" and n.band in ("immediate", "near"))
                or (n.motion_state in ("approaching_user", "crossing_path") and n.band in ("immediate", "near"))
            )
        ]
        if warning_nodes:
            top = max(warning_nodes, key=lambda n: n.risk_score)
            cz_key = (top.label, top.zone)
            prev_cz = self._class_zone_last.get(cz_key)
            prev_band = top.last_announced_band or (prev_cz[1] if prev_cz else None)
            prev_stage = top.last_announced_stage or (prev_cz[2] if prev_cz else "")
            last_ts = top.last_announced_at if top.last_announced_at is not None else (prev_cz[0] if prev_cz else -1e9)

            if prev_stage == "stop" and (now_s - last_ts) < self.same_track_cooldown_s:
                return NavigationAlert(False, PRIORITY_WARNING, False, "", "", "post_stop_downgrade_suppressed")

            can_warn = (
                (now_s - self._last_any_spoken_at) >= 2.2
                and (
                    self._is_risk_escalation(prev_band, top.band, prev_stage, "slow")
                    or (now_s - last_ts) >= self.same_track_cooldown_s
                )
            )
            if can_warn:
                msg = format_scene_graph_guidance(
                    label=top.label,
                    zone=top.zone,
                    band=top.band,
                    estimated_steps=self._effective_steps(top),
                    motion_state=self._effective_motion(top),
                    stage="slow",
                    direction_confident=top.direction_confident,
                )
                spoken_nodes = [top]
                commit_entries = [(top.node_id, top.label, top.zone, top.band, "slow")]

                # Include up to 2 simultaneous distinct secondary hazards (risk >= 45)
                # so multi-object frames report urgent hazard FIRST, then nearby companions cleanly.
                sec_grouped: Dict[Tuple[str, str], List[SceneNode]] = {}
                for n in reliable:
                    if n.node_id == top.node_id or (n.label, n.zone) == (top.label, top.zone):
                        continue
                    if n.risk_score >= 45.0 and n.band in ("immediate", "near", "medium"):
                        sec_grouped.setdefault((n.label, n.zone), []).append(n)

                if sec_grouped:
                    ranked_sec = sorted(
                        sec_grouped.items(),
                        key=lambda kv: (
                            -max(x.risk_score for x in kv[1]),
                            min(BAND_RANK[x.band] for x in kv[1]),
                            ZONE_RANK.get(kv[0][1], 3),
                        ),
                    )[:2]
                    sec_entries: List[Tuple[str, str, int, str, Optional[int], bool]] = []
                    for (slbl, szone), sgrp in ranked_sec:
                        s_top = max(sgrp, key=lambda x: x.risk_score)
                        sec_entries.append(
                            (slbl, szone, len(sgrp), s_top.band, self._effective_steps(s_top), s_top.direction_confident)
                        )
                        spoken_nodes.append(s_top)
                        commit_entries.append((s_top.node_id, s_top.label, s_top.zone, s_top.band, "standard"))
                    msg = compose_warning_with_companions(msg, sec_entries, max_companions=2)

                self._pending_commit = {
                    "kind": "nodes",
                    "now_s": now_s,
                    "nodes": commit_entries,
                }
                if not defer_commit:
                    self.commit_pending()
                sig = "|".join(f"{n.label}:{n.zone}:{n.band}" for n in spoken_nodes) + ":slow"
                return NavigationAlert(
                    should_speak=True,
                    priority=PRIORITY_WARNING,
                    interrupt=False,
                    roman_urdu=msg.roman_urdu,
                    urdu_tts=msg.urdu_tts,
                    reason=f"sg_warning_{top.motion_state}",
                    signature=sig,
                    items=[n.to_dict() for n in spoken_nodes],
                    risk_score=round(float(top.risk_score), 1),
                )

        # Rate-limit calm navigation updates so user isn't overwhelmed (F5 fix!)
        if (now_s - self._last_any_spoken_at) < self.min_gap_non_critical_s:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "calm_gap_cooldown")

        # 4. Calm NAVIGATION update: include close/medium indoor items (risk >= 28), skip far side clutter!
        actionable = [
            n
            for n in reliable
            if n.risk_score >= 28.0
            and not (n.zone != "center" and n.band == "far" and n.motion_state == "parallel_side")
        ]
        if not actionable:
            return NavigationAlert(False, PRIORITY_INFO, False, "", "", "low_risk_clutter_suppressed")

        # Group by (label, zone) and rank by highest risk_score first (keep up to 3 so a 3rd hazard is not silenced!)
        grouped: Dict[Tuple[str, str], List[SceneNode]] = {}
        for n in actionable:
            grouped.setdefault((n.label, n.zone), []).append(n)

        ranked_groups = sorted(
            grouped.items(),
            key=lambda kv: (
                -max(x.risk_score for x in kv[1]),
                min(BAND_RANK[x.band] for x in kv[1]),
                ZONE_RANK.get(kv[0][1], 3),
            ),
        )[:3]

        should_emit = False
        entries: List[Tuple[str, str, int, str, Optional[int], bool]] = []
        chosen_nodes: List[SceneNode] = []

        for (lbl, zone), grp in ranked_groups:
            top_n = max(grp, key=lambda x: x.risk_score)
            prev_cz = self._class_zone_last.get((lbl, zone))
            prev_band = top_n.last_announced_band or (prev_cz[1] if prev_cz else None)
            prev_stage = top_n.last_announced_stage or (prev_cz[2] if prev_cz else "")
            last_ts = top_n.last_announced_at if top_n.last_announced_at is not None else (prev_cz[0] if prev_cz else -1e9)

            is_new = prev_band is None
            escalating = self._is_risk_escalation(prev_band, top_n.band, prev_stage, "standard")
            expired_and_active = (now_s - last_ts) >= self.same_class_zone_cooldown_s and not top_n.stationary

            if is_new or (escalating and (now_s - last_ts) >= 3.0) or (expired_and_active and top_n.zone == "center"):
                should_emit = True

            entries.append((lbl, zone, len(grp), top_n.band, self._effective_steps(top_n), top_n.direction_confident))
            chosen_nodes.append(top_n)

        if not should_emit:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "sg_unchanged_or_receding")

        if len(entries) == 1 and entries[0][2] == 1:
            n0 = chosen_nodes[0]
            msg = format_scene_graph_guidance(
                label=n0.label,
                zone=n0.zone,
                band=n0.band,
                estimated_steps=self._effective_steps(n0),
                motion_state=self._effective_motion(n0),
                stage="standard",
                direction_confident=n0.direction_confident,
            )
        else:
            msg = format_multi_object_navigation(entries)

        if not msg.roman_urdu:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "empty_message")

        self._pending_commit = {
            "kind": "nodes",
            "now_s": now_s,
            "nodes": [(n.node_id, n.label, n.zone, n.band, "standard") for n in chosen_nodes],
        }
        if not defer_commit:
            self.commit_pending()

        sig = "|".join(f"{l}:{z}:{c}:{b}" for l, z, c, b, _, _ in entries)
        prio = PRIORITY_NAVIGATION if min(n.tier for n in chosen_nodes) <= 2 else PRIORITY_INFO
        max_risk = max((float(n.risk_score) for n in chosen_nodes), default=0.0)
        return NavigationAlert(
            should_speak=True,
            priority=prio,
            interrupt=False,
            roman_urdu=msg.roman_urdu,
            urdu_tts=msg.urdu_tts,
            reason="sg_scene_update",
            signature=sig,
            items=[n.to_dict() for n in chosen_nodes],
            risk_score=round(max_risk, 1),
        )
