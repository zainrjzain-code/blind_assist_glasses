"""Non-repetitive, blind-safety-prioritized scene announcement planner (Phase 2+)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from audio.english_tts import format_english_announcement
from audio.roman_urdu_tts import format_roman_urdu_announcement
from audio.urdu_tts import format_urdu_announcement
from config.settings import SpeechConfig
from detection.object_tracker import TrackedObject

ZONE_PRIORITY: Dict[str, int] = {
    "center": 0,
    "left": 1,
    "right": 2,
}

# Assistive safety importance tiers for a blind user (lower number = announced FIRST)
IMPORTANCE_PRIORITY: Dict[str, int] = {
    # Tier 0: Moving hazards / people / vehicles / sharp items
    "car": 0,
    "motorcycle": 0,
    "bicycle": 0,
    "bus": 0,
    "truck": 0,
    "stairs": 0,
    "person": 0,
    "dog": 0,
    "knife": 0,
    "scissors": 0,
    # Tier 1: Major physical path obstacles / furniture / exits
    "door": 1,
    "chair": 1,
    "dining table": 1,
    "table": 1,
    "couch": 1,
    "sofa": 1,
    "bed": 1,
    "bench": 1,
    "cabinet": 1,
    "suitcase": 1,
    "backpack": 1,
    "bag": 1,
    "refrigerator": 1,
    "potted plant": 1,
    "sink": 1,
    "toilet": 1,
    # Tier 2: Everyday interactive / tabletop objects
    "laptop": 2,
    "cell phone": 2,
    "mobile phone": 2,
    "bottle": 2,
    "cup": 2,
    "bowl": 2,
    "tv": 2,
    "book": 2,
    "keyboard": 2,
    "mouse": 2,
    "handbag": 2,
    "umbrella": 2,
    "remote": 2,
    "clock": 2,
    "vase": 2,
    "cat": 2,
}


def object_importance(label: str) -> int:
    """Return blind-safety priority tier (0=highest urgency, 3=background)."""
    return IMPORTANCE_PRIORITY.get(label.strip().lower(), 3)


@dataclass
class AnnouncementPlan:
    """Output of the announcement planner."""

    should_speak: bool
    language: str
    text: str
    scene_signature: str
    reason: str
    items: List[Tuple[str, str, int]]


class AnnouncementManager:
    """Prioritizes blind-safety hazards, describes full multi-object scenes, and prevents repeats."""

    def __init__(self, config: Optional[SpeechConfig] = None) -> None:
        self.config = config or SpeechConfig()
        self._last_spoken_signature: str = ""
        self._last_spoken_at: float = -1e9
        self._group_last_spoken: Dict[Tuple[str, str], float] = {}

    def reset(self) -> None:
        """Reset cooldown state when camera stream restarts."""
        self._last_spoken_signature = ""
        self._last_spoken_at = -1e9
        self._group_last_spoken.clear()

    def plan(
        self,
        tracks: List[TrackedObject],
        now_s: float,
        audio_busy: bool = False,
        language: Optional[str] = None,
    ) -> AnnouncementPlan:
        """Decide what (if anything) to speak based on confirmed tracks and blind-safety priority."""
        lang = language or self.config.language

        if audio_busy:
            return AnnouncementPlan(False, lang, "", "", "audio_busy", [])

        if now_s - self._last_spoken_at < self.config.min_utterance_gap_s:
            return AnnouncementPlan(False, lang, "", "", "min_gap_cooldown", [])

        min_hits = self.config.min_track_hits if self.config.require_confirmed_tracks else 1
        # Allow recently tracked objects (missed <= 2) so co-occurring objects in low-light
        # ESP32-CAM frames aren't dropped by single-frame flicker when composing multi-object scenes.
        visible = [t for t in tracks if t.missed <= 2]
        confirmed = [t for t in visible if t.hits >= min_hits]

        if not confirmed:
            self._last_spoken_signature = ""
            return AnnouncementPlan(False, lang, "", "", "no_confirmed_objects", [])

        # Whole-scene inclusion: once at least one object is confirmed, also include any
        # co-occurring visible objects (confidence >= 0.30) in the same frame so the blind user
        # hears EVERY important object in front/left/right together in one smooth sentence.
        eligible = list(confirmed)
        confirmed_ids = {t.track_id for t in confirmed}
        for t in visible:
            if t.track_id not in confirmed_ids and t.confidence >= 0.30:
                eligible.append(t)

        groups: Dict[Tuple[str, str], List[TrackedObject]] = {}
        for t in eligible:
            groups.setdefault((t.label, t.zone), []).append(t)

        # Sort by:
        # 1. Center zone (directly ahead) first, then left, then right
        # 2. Blind-safety importance tier (hazards/people -> obstacles/furniture -> everyday items)
        # 3. Larger visual presence in frame
        # 4. Higher count
        ranked = sorted(
            groups.items(),
            key=lambda kv: (
                ZONE_PRIORITY.get(kv[0][1], 9),
                object_importance(kv[0][0]),
                -max(obj.area for obj in kv[1]),
                -len(kv[1]),
                kv[0][0],
            ),
        )

        # Also check if a critical hazard (Tier 0) is on left/right while center only has Tier 2+
        # — put the highest-importance groups first when selecting top N objects!
        by_safety = sorted(
            groups.items(),
            key=lambda kv: (
                object_importance(kv[0][0]),
                ZONE_PRIORITY.get(kv[0][1], 9),
                -max(obj.area for obj in kv[1]),
                -len(kv[1]),
                kv[0][0],
            ),
        )
        top_keys = {kv[0] for kv in by_safety[: self.config.max_objects_per_utterance]}

        # Present selected items in clear safety-first + zone-grouped order:
        # If any Tier-0 hazard is present, ensure its zone comes first in the final list!
        selected_ranked = [kv for kv in ranked if kv[0] in top_keys]
        selected: List[Tuple[str, str, int]] = [
            (label, zone, len(objs)) for (label, zone), objs in selected_ranked
        ]

        signature = "|".join(f"{label}:{zone}:{count}" for label, zone, count in sorted(selected))
        if (
            signature == self._last_spoken_signature
            and (now_s - self._last_spoken_at) < self.config.same_scene_cooldown_s
        ):
            return AnnouncementPlan(False, lang, "", signature, "same_scene_cooldown", selected)

        # Suppress if every selected (label, zone) was already spoken within same_scene_cooldown_s
        # even if an object briefly flickered out for a frame.
        all_recent = all(
            (now_s - self._group_last_spoken.get((lbl, zn), -1e9)) < self.config.same_scene_cooldown_s
            for lbl, zn, _ in selected
        )
        if all_recent:
            return AnnouncementPlan(False, lang, "", signature, "group_cooldown", selected)

        if lang == "ur":
            text = format_urdu_announcement(selected)
        elif lang == "ur-roman":
            text = format_roman_urdu_announcement(selected)
        else:
            text = format_english_announcement(selected)

        return AnnouncementPlan(True, lang, text, signature, "scene_changed_or_expired", selected)

    def mark_spoken(self, plan: AnnouncementPlan, now_s: float) -> None:
        """Record that the planned announcement actually began playing."""
        if not plan.should_speak or not plan.text:
            return
        self._last_spoken_signature = plan.scene_signature
        self._last_spoken_at = now_s
        for label, zone, _ in plan.items:
            self._group_last_spoken[(label, zone)] = now_s
