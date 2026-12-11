"""Safety-first blind navigation planner with state tracking, progressive warnings,
uncertain-detection caution, and priority-queue interrupt classification.

Priority levels (for interruptible audio queue):
    0 = CRITICAL   -> interrupts lower-priority speech (immediate path danger / stop!)
    1 = WARNING    -> approaching obstacle / slow-down / uncertain obstacle ahead
    2 = NAVIGATION -> confirmed landmarks & calm multi-object scene updates
    3 = INFO       -> close relevant secondary items / path cleared updates
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from audio.urdu_navigator_tts import (
    UrduSpeechText,
    format_multi_object_navigation,
    format_path_cleared,
    format_progressive_guidance,
    format_uncertain_obstacle_caution,
)
from detection.object_tracker import TrackedObject
from intelligence.distance_estimator import ProximityEstimate, estimate_proximity

PRIORITY_CRITICAL = 0
PRIORITY_WARNING = 1
PRIORITY_NAVIGATION = 2
PRIORITY_INFO = 3

# Blind-walker safety ranking (NOT raw model confidence or box size)
IMMEDIATE_DANGER_CLASSES = {
    "stairs",
    "curb",
    "footpath edge",
    "pothole",
    "wall",
    "car",
    "rickshaw",
    "motorcycle",
    "bicycle",
    "bus",
    "truck",
    "cart",
    "speed breaker",
    "manhole",
    "cow",
    "dog",
    "knife",
}

PATH_OBSTACLE_CLASSES = {
    "person",
    "door",
    "chair",
    "dining table",
    "table",
    "couch",
    "sofa",
    "bed",
    "bench",
    "cabinet",
    "suitcase",
    "backpack",
    "bag",
    "refrigerator",
    "potted plant",
    "sink",
}

WALKING_LANDMARK_CLASSES = {
    "footpath",
    "crossing",
    "stairs",
    "door",
}

# Everyday items ONLY spoken when near/immediate (never spam when far!)
CLOSE_ONLY_RELEVANT_CLASSES = {
    "bottle",
    "cup",
    "bowl",
    "laptop",
    "cell phone",
    "mobile phone",
    "book",
    "tv",
    "handbag",
    "umbrella",
    "cat",
}

# Irrelevant indoor noise classes ignored during walking guidance
IGNORED_WALKING_CLASSES = {
    "clock",
    "vase",
    "tie",
    "toothbrush",
    "hair drier",
    "teddy bear",
    "remote",
    "keyboard",
    "mouse",
    "toilet",
    "scissors",
    "airplane",
    "boat",
    "surfboard",
    "kite",
    "giraffe",
    "zebra",
    "elephant",
    "bear",
    "sheep",
    "cow",
    "horse",
    "fire hydrant",
    "parking meter",
}

BAND_RANK = {"immediate": 0, "near": 1, "medium": 2, "far": 3}
ZONE_RANK = {"center": 0, "left": 1, "right": 2}


def safety_tier(label: str) -> int:
    """Rank objects by real-world importance for a blind walker (0=highest)."""
    k = label.strip().lower()
    if k in IMMEDIATE_DANGER_CLASSES:
        return 0
    if k in PATH_OBSTACLE_CLASSES:
        return 1
    if k in WALKING_LANDMARK_CLASSES:
        return 2
    if k in CLOSE_ONLY_RELEVANT_CLASSES:
        return 3
    return 4


@dataclass
class NavigationAlert:
    """Actionable speech event produced by NavigationPlanner."""

    should_speak: bool
    priority: int
    interrupt: bool
    roman_urdu: str
    urdu_tts: str
    reason: str
    signature: str = ""
    items: List[Dict] = field(default_factory=list)
    risk_score: float = 0.0


@dataclass
class _ObjectSpeechState:
    last_band: str
    last_zone: str
    last_stage: str
    last_spoken_at: float
    stop_warned_while_stationary: bool = False


class NavigationPlanner:
    """Stateful blind-navigation decision engine.

    Handles:
    - Safety-first object ranking (hazards -> path obstacles -> landmarks -> close items)
    - Honest approximate step (qadam) estimation & approaching/stopped detection
    - Progressive alerts (early awareness -> slow down -> stop -> step up / cleared)
    - Uncertainty caution when center detection is low-confidence (never fakes facts!)
    - Non-repetition when object remains unchanged or user has stopped
    - Automatic clearing/update when an obstacle passes out of the center path
    """

    def __init__(
        self,
        min_confirmed_hits: int = 2,
        uncertain_conf_floor: float = 0.35,
        uncertain_conf_ceiling: float = 0.46,
        same_state_cooldown_s: float = 10.0,
        critical_approaching_reminder_s: float = 5.0,
        min_gap_non_critical_s: float = 2.0,
        clear_after_empty_s: float = 4.0,
    ) -> None:
        self.min_confirmed_hits = min_confirmed_hits
        self.uncertain_conf_floor = uncertain_conf_floor
        self.uncertain_conf_ceiling = uncertain_conf_ceiling
        self.same_state_cooldown_s = same_state_cooldown_s
        self.critical_approaching_reminder_s = critical_approaching_reminder_s
        self.min_gap_non_critical_s = min_gap_non_critical_s
        self.clear_after_empty_s = clear_after_empty_s

        self._object_states: Dict[Tuple[str, str], _ObjectSpeechState] = {}
        self._last_any_spoken_at: float = -1e9
        self._active_center_stop: Optional[Tuple[str, float]] = None  # (label, last_seen_at)
        self._last_uncertain_caution_at: float = -1e9
        self._last_cleared_at: float = -1e9

    def reset(self) -> None:
        self._object_states.clear()
        self._last_any_spoken_at = -1e9
        self._active_center_stop = None
        self._last_uncertain_caution_at = -1e9
        self._last_cleared_at = -1e9

    def evaluate(
        self,
        tracks: List[TrackedObject],
        now_s: float,
        direction_calibrated: bool = True,
        frame_valid_for_clear: bool = True,
    ) -> NavigationAlert:
        """Evaluate current tracked objects and decide whether to queue/interrupt speech."""
        # Filter recently active tracks (resilient to 1-2 frame low-light flicker)
        recent = [t for t in tracks if t.missed <= 2]
        confirmed = [t for t in recent if t.hits >= self.min_confirmed_hits]

        # Expire stale object states (> 20s unseen)
        self._object_states = {
            k: v for k, v in self._object_states.items() if (now_s - v.last_spoken_at) < 20.0
        }

        # Check if a previously blocking center obstacle has now passed/cleared
        center_blocking_present = any(
            t.zone == "center" and t.label.lower() not in IGNORED_WALKING_CLASSES
            for t in recent
        )
        if self._active_center_stop is not None:
            stop_label, last_seen = self._active_center_stop
            if center_blocking_present:
                self._active_center_stop = (stop_label, now_s)
            elif frame_valid_for_clear and (now_s - last_seen) >= self.clear_after_empty_s:
                self._active_center_stop = None
                if (now_s - self._last_cleared_at) >= 5.0:
                    self._last_cleared_at = now_s
                    self._last_any_spoken_at = now_s
                    msg = format_path_cleared()
                    return NavigationAlert(
                        should_speak=True,
                        priority=PRIORITY_INFO,
                        interrupt=False,
                        roman_urdu=msg.roman_urdu,
                        urdu_tts=msg.urdu_tts,
                        reason="obstacle_cleared",
                        signature="path_cleared",
                    )

        if not confirmed:
            return NavigationAlert(False, PRIORITY_INFO, False, "", "", "no_confirmed_objects")

        # Build enriched candidates with proximity & direction confidence
        candidates: List[Tuple[TrackedObject, ProximityEstimate, int, bool]] = []
        uncertain_center_close: Optional[Tuple[TrackedObject, ProximityEstimate]] = None

        for t in confirmed:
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
            # Direction is only claimed confidently if camera orientation is calibrated
            # and the object doesn't span nearly the entire frame width (>85%).
            dir_conf = direction_calibrated and (box_w < 0.85)

            # Low-confidence close obstacle directly in center path -> cautious warning!
            if (
                t.zone == "center"
                and self.uncertain_conf_floor <= t.confidence < self.uncertain_conf_ceiling
                and prox.band in ("immediate", "near")
            ):
                if uncertain_center_close is None or t.area > uncertain_center_close[0].area:
                    uncertain_center_close = (t, prox)
                continue

            # Ignore low-confidence non-center detections to suppress false positives
            if t.confidence < self.uncertain_conf_ceiling:
                continue

            # Requirement #3: secondary everyday objects ONLY when near/immediate & relevant
            if tier >= 3 and prox.band not in ("immediate", "near"):
                continue

            candidates.append((t, prox, tier, dir_conf))

        # 1. Check for CRITICAL immediate danger in path (can interrupt lower-priority speech!)
        critical_candidates = [
            (t, prox, tier, dconf)
            for (t, prox, tier, dconf) in candidates
            if (
                (tier == 0 and prox.band in ("immediate", "near") and t.zone == "center")
                or (tier == 0 and prox.band == "immediate")
                or (tier == 1 and prox.band == "immediate" and t.zone == "center")
            )
        ]

        if critical_candidates:
            critical_candidates.sort(
                key=lambda x: (BAND_RANK[x[1].band], x[2], ZONE_RANK[x[0].zone], -x[0].area)
            )
            top_t, top_prox, top_tier, top_dconf = critical_candidates[0]
            lbl = top_t.label.strip().lower()
            key = (lbl, top_t.zone)
            prev = self._object_states.get(key)

            # Determine progressive stage: stop vs step_up vs slow
            if lbl in {"footpath", "curb", "footpath edge"} and top_prox.band == "immediate":
                if prev and prev.last_stage == "stop" and top_prox.stationary:
                    stage = "step_up"
                else:
                    stage = "stop"
            elif top_prox.band == "immediate":
                stage = "stop"
            elif top_prox.approaching:
                stage = "slow"
            else:
                stage = "slow" if top_tier == 0 and top_t.zone == "center" else "standard"

            # Never spam "ruk jaiye" endlessly once user has already stopped or is NOT approaching!
            if prev is not None and prev.last_stage == stage and prev.last_band == top_prox.band:
                if top_prox.stationary or (stage == "stop" and not top_prox.approaching):
                    return NavigationAlert(False, PRIORITY_CRITICAL, False, "", "", "user_stopped_no_repeat")
                if stage == "stop" and (now_s - prev.last_spoken_at) < self.critical_approaching_reminder_s:
                    return NavigationAlert(False, PRIORITY_CRITICAL, False, "", "", "critical_cooldown")
                if stage != "stop" and (now_s - prev.last_spoken_at) < self.same_state_cooldown_s:
                    return NavigationAlert(False, PRIORITY_WARNING, False, "", "", "warning_cooldown")

            msg = format_progressive_guidance(
                label=lbl,
                zone=top_t.zone,
                band=top_prox.band,
                estimated_steps=top_prox.estimated_steps,
                approaching=top_prox.approaching,
                stage=stage,
                direction_confident=top_dconf,
            )
            self._object_states[key] = _ObjectSpeechState(
                last_band=top_prox.band,
                last_zone=top_t.zone,
                last_stage=stage,
                last_spoken_at=now_s,
                stop_warned_while_stationary=(stage == "stop" and top_prox.stationary),
            )
            self._last_any_spoken_at = now_s
            if stage == "stop" and top_t.zone == "center":
                self._active_center_stop = (lbl, now_s)

            is_critical = stage == "stop"
            return NavigationAlert(
                should_speak=True,
                priority=PRIORITY_CRITICAL if is_critical else PRIORITY_WARNING,
                interrupt=is_critical,
                roman_urdu=msg.roman_urdu,
                urdu_tts=msg.urdu_tts,
                reason=f"progressive_{stage}",
                signature=f"{lbl}:{top_t.zone}:{top_prox.band}:{stage}",
                items=[
                    {
                        "label": lbl,
                        "zone": top_t.zone,
                        "band": top_prox.band,
                        "steps": top_prox.estimated_steps,
                        "stage": stage,
                        "tier": top_tier,
                    }
                ],
            )

        # 2. If only an uncertain close obstacle is directly ahead -> speak cautious warning!
        if not candidates and uncertain_center_close is not None:
            u_t, u_prox = uncertain_center_close
            if (now_s - self._last_uncertain_caution_at) >= self.same_state_cooldown_s and not u_prox.stationary:
                self._last_uncertain_caution_at = now_s
                self._last_any_spoken_at = now_s
                msg = format_uncertain_obstacle_caution()
                return NavigationAlert(
                    should_speak=True,
                    priority=PRIORITY_WARNING,
                    interrupt=False,
                    roman_urdu=msg.roman_urdu,
                    urdu_tts=msg.urdu_tts,
                    reason="uncertain_center_obstacle",
                    signature=f"uncertain:center:{u_prox.band}",
                    items=[{"label": "uncertain", "zone": "center", "band": u_prox.band, "steps": u_prox.estimated_steps}],
                )
            return NavigationAlert(False, PRIORITY_WARNING, False, "", "", "uncertain_cooldown")

        if not candidates:
            return NavigationAlert(False, PRIORITY_INFO, False, "", "", "no_relevant_objects")

        # Rate limit non-critical updates
        if (now_s - self._last_any_spoken_at) < self.min_gap_non_critical_s:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "min_gap_cooldown")

        # 3. Approaching obstacle slow-down alert (center near + growing)
        approaching_center = [
            c for c in candidates if c[0].zone == "center" and c[1].approaching and c[1].band == "near" and c[2] <= 2
        ]
        if approaching_center:
            approaching_center.sort(key=lambda x: (x[2], BAND_RANK[x[1].band], -x[0].area))
            t, prox, tier, dconf = approaching_center[0]
            lbl = t.label.strip().lower()
            key = (lbl, t.zone)
            prev = self._object_states.get(key)
            if prev is None or prev.last_stage != "slow" or (now_s - prev.last_spoken_at) >= self.same_state_cooldown_s:
                msg = format_progressive_guidance(
                    label=lbl,
                    zone=t.zone,
                    band=prox.band,
                    estimated_steps=prox.estimated_steps,
                    approaching=True,
                    stage="slow",
                    direction_confident=dconf,
                )
                self._object_states[key] = _ObjectSpeechState(prox.band, t.zone, "slow", now_s)
                self._last_any_spoken_at = now_s
                return NavigationAlert(
                    should_speak=True,
                    priority=PRIORITY_WARNING,
                    interrupt=False,
                    roman_urdu=msg.roman_urdu,
                    urdu_tts=msg.urdu_tts,
                    reason="approaching_slow_down",
                    signature=f"{lbl}:{t.zone}:{prox.band}:slow",
                    items=[{"label": lbl, "zone": t.zone, "band": prox.band, "steps": prox.estimated_steps, "stage": "slow"}],
                )

        # 4. Multi-object ordered navigation update:
        # Group by (label, zone), rank by: safety tier -> center first -> closer band -> larger presence
        grouped: Dict[Tuple[str, str], List[Tuple[TrackedObject, ProximityEstimate, int, bool]]] = {}
        for item in candidates:
            key = (item[0].label.strip().lower(), item[0].zone)
            grouped.setdefault(key, []).append(item)

        ranked_groups = sorted(
            grouped.items(),
            key=lambda kv: (
                min(x[2] for x in kv[1]),  # safety tier FIRST
                ZONE_RANK.get(kv[0][1], 9),  # center -> left -> right
                min(BAND_RANK[x[1].band] for x in kv[1]),  # closer first
                -max(x[0].area for x in kv[1]),
                kv[0][0],
            ),
        )

        # Keep up to 3 most important groups so spoken guidance stays brief & calm
        top_groups = ranked_groups[:3]

        # Decide whether at least one group is NEW or meaningfully changed (proximity/zone)
        changed = False
        entries: List[Tuple[str, str, int, str, Optional[int], bool]] = []
        items_meta: List[Dict] = []

        for (lbl, zone), grp in top_groups:
            closest = min(grp, key=lambda x: BAND_RANK[x[1].band])
            prox = closest[1]
            dconf = closest[3]
            prev = self._object_states.get((lbl, zone))

            is_new = prev is None
            band_changed = prev is not None and (prev.last_band != prox.band)
            expired = prev is not None and (now_s - prev.last_spoken_at) >= self.same_state_cooldown_s

            # Do NOT repeat stationary unchanged objects unless brand new or band changed
            if is_new or band_changed or (expired and not prox.stationary):
                changed = True

            entries.append((lbl, zone, len(grp), prox.band, prox.estimated_steps, dconf))
            items_meta.append(
                {
                    "label": lbl,
                    "zone": zone,
                    "count": len(grp),
                    "band": prox.band,
                    "steps": prox.estimated_steps,
                    "tier": closest[2],
                }
            )

        if not changed:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "unchanged_scene_suppressed")

        msg = format_multi_object_navigation(entries)
        if not msg.roman_urdu:
            return NavigationAlert(False, PRIORITY_NAVIGATION, False, "", "", "empty_message")

        for lbl, zone, _, band, _, _ in entries:
            self._object_states[(lbl, zone)] = _ObjectSpeechState(band, zone, "standard", now_s)
        self._last_any_spoken_at = now_s

        sig = "|".join(f"{l}:{z}:{c}:{b}" for l, z, c, b, _, _ in entries)
        top_tier = min(m["tier"] for m in items_meta)
        prio = PRIORITY_NAVIGATION if top_tier <= 2 else PRIORITY_INFO
        return NavigationAlert(
            should_speak=True,
            priority=prio,
            interrupt=False,
            roman_urdu=msg.roman_urdu,
            urdu_tts=msg.urdu_tts,
            reason="scene_update",
            signature=sig,
            items=items_meta,
        )
