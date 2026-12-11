"""Calm, concise Roman Urdu + Piper-tuned Urdu navigation phrase generator.

Design rules (strictly matching blind-navigation requirements):
- Everyday conversational Roman Urdu — no English sentences, no meters, no
  confidence percentages, no unnecessary chatter.
- Always qualifies monocular step counts honestly as approximate estimates
  ("taqreeban aik qadam", "taqreeban do qadam", "qareeb", "door").
- Produces BOTH:
  1. `roman_urdu`: Clean human-readable Roman Urdu for display/logs.
  2. `urdu_tts`: Pronunciation-tuned Urdu script specifically tested with
     open-source Piper `ur_PK-fasih-medium` (MIT) and fallback Urdu TTS.
- Uncertain detections NEVER claim "mehfooz raasta" or "footpath"; they use
  cautious guidance: "Aagay raaste mein rukawat lag rahi hai, zara thehr jaiye."
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


@dataclass(frozen=True)
class UrduSpeechText:
    """Dual Roman Urdu (display) + tuned Urdu script (TTS pronunciation) utterance."""

    roman_urdu: str
    urdu_tts: str


# (roman_singular, roman_plural, urdu_singular, urdu_plural) — Aam rozmarra Pakistani Urdu
NAV_LABELS: Dict[str, Tuple[str, str, str, str]] = {
    # Immediate dangers & path obstacles
    "person": ("banda", "log", "بندہ", "لوگ"),
    "car": ("gaari", "gaariyan", "گاڑی", "گاڑیاں"),
    "rickshaw": ("riksha", "rikshay", "رکشہ", "رکشے"),
    "motorcycle": ("bike", "bikes", "بائیک", "بائیکس"),
    "bicycle": ("cycle", "cyclain", "سائیکل", "سائیکلیں"),
    "bus": ("bus", "busain", "بس", "بسیں"),
    "truck": ("truck", "truck", "ٹرک", "ٹرک"),
    "cart": ("rehri", "rehriyan", "ریڑھی", "ریڑھیاں"),
    "speed breaker": ("speed breaker", "speed breaker", "اسپیڈ بریکر", "اسپیڈ بریکر"),
    "manhole": ("gutter", "gutter", "گٹر", "گٹر"),
    "cow": ("gaaye", "gaayein", "گائے", "گائیں"),
    "stairs": ("seedhiyan", "seedhiyan", "سیڑھیاں", "سیڑھیاں"),
    "footpath": ("footpath", "footpath", "فٹ پاتھ", "فٹ پاتھ"),
    "curb": ("footpath ka kinara", "footpath ka kinara", "فٹ پاتھ کا کنارہ", "فٹ پاتھ کا کنارہ"),
    "footpath edge": ("footpath ka kinara", "footpath ka kinara", "فٹ پاتھ کا کنارہ", "فٹ پاتھ کا کنارہ"),
    "pothole": ("gaddha", "gaddhay", "گڑھا", "گڑھے"),
    "wall": ("deewar", "deewarain", "دیوار", "دیواریں"),
    "door": ("darwaza", "darwazay", "دروازہ", "دروازے"),
    "crossing": ("crossing", "crossing", "کراسنگ", "کراسنگ"),
    "dog": ("kutta", "kuttay", "کتا", "کتے"),
    "knife": ("chhuri", "chhuri", "چھری", "چھری"),
    # Furniture / indoor obstacles
    "chair": ("kursi", "kursiyan", "کرسی", "کرسیاں"),
    "dining table": ("table", "tables", "ٹیبل", "ٹیبل"),
    "table": ("table", "tables", "ٹیبل", "ٹیبل"),
    "couch": ("sofa", "sofay", "صوفہ", "صوفے"),
    "sofa": ("sofa", "sofay", "صوفہ", "صوفے"),
    "bed": ("bed", "bed", "بیڈ", "بیڈ"),
    "bench": ("bench", "bench", "بینچ", "بینچ"),
    "cabinet": ("almari", "almariyan", "الماری", "الماریاں"),
    "suitcase": ("suitcase", "suitcase", "سوٹ کیس", "سوٹ کیس"),
    "backpack": ("bag", "bag", "بیگ", "بیگ"),
    "bag": ("bag", "bag", "بیگ", "بیگ"),
    "handbag": ("bag", "bag", "بیگ", "بیگ"),
    "refrigerator": ("fridge", "fridge", "فریج", "فریج"),
    "potted plant": ("gamla", "gamlay", "گملا", "گملے"),
    "sink": ("sink", "sink", "سنک", "سنک"),
    # Close everyday objects (only announced when near/relevant)
    "bottle": ("botal", "botalain", "بوتل", "بوتلیں"),
    "cup": ("cup", "cup", "کپ", "کپ"),
    "bowl": ("piyala", "piyalay", "پیالہ", "پیالے"),
    "laptop": ("laptop", "laptop", "لیپ ٹاپ", "لیپ ٹاپ"),
    "cell phone": ("mobile", "mobile", "موبائل", "موبائل"),
    "mobile phone": ("mobile", "mobile", "موبائل", "موبائل"),
    "book": ("kitaab", "kitabain", "کتاب", "کتابیں"),
    "tv": ("TV", "TV", "ٹی وی", "ٹی وی"),
    "cat": ("billi", "billiyan", "بلی", "بلیاں"),
    "umbrella": ("chatri", "chatriyan", "چھتری", "چھتریاں"),
}

# Plural-only nouns in Urdu (always take "hain")
PLURAL_ONLY_URDU = {"stairs"}

ROMAN_NUM = {1: "aik", 2: "do", 3: "teen", 4: "char", 5: "paanch"}
URDU_NUM = {1: "ایک", 2: "دو", 3: "تین", 4: "چار", 5: "پانچ"}


def _noun_pair(label: str, count: int) -> Tuple[str, str, bool]:
    """Return (roman_phrase, urdu_phrase, is_plural)."""
    key = label.strip().lower()
    if key in NAV_LABELS:
        rs, rp, us, up = NAV_LABELS[key]
    else:
        # Unknown label: everyday spoken "koi cheez" — never heavy textbook Urdu or raw English!
        rs, rp, us, up = ("koi cheez", "kuch cheezain", "کوئی چیز", "کچھ چیزیں")

    if key in PLURAL_ONLY_URDU:
        return rs, us, True
    if count <= 1:
        # Landmarks like footpath / curb / crossing sound more natural without "aik"
        if key in {"footpath", "curb", "footpath edge", "crossing", "wall"}:
            return rs, us, False
        return rs, us, False
    rn = ROMAN_NUM.get(count, str(count))
    un = URDU_NUM.get(count, str(count))
    return f"{rn} {rp}", f"{un} {up}", True


def _direction_pair(zone: str, direction_confident: bool = True) -> Tuple[str, str]:
    """Return everyday conversational (roman_direction, urdu_direction)."""
    if not direction_confident:
        return ("aagay", "آگے")
    if zone == "left":
        return ("baayein", "بائیں")
    if zone == "right":
        return ("daayein", "دائیں")
    return ("samne", "سامنے")


def format_uncertain_obstacle_caution() -> UrduSpeechText:
    """Cautious everyday prompt when an obstacle ahead is low-confidence or ambiguous."""
    return UrduSpeechText(
        roman_urdu="Samne kuch lag raha hai, zara ruk jayein.",
        urdu_tts="سامنے کچھ لگ رہا ہے، ذرا رک جائیں۔",
    )


def format_path_cleared() -> UrduSpeechText:
    """Honest everyday update when camera no longer sees a previously blocking object.

    IMPORTANT SAFETY RULE: Absence of visual detection does NOT prove the path is
    physically clear or safe (blind spots, low curbs, glass, or dark hazards may remain).
    """
    return UrduSpeechText(
        roman_urdu="Samne abhi kuch nazar nahi aa raha, dhyan se chalein.",
        urdu_tts="سامنے ابھی کچھ نظر نہیں آ رہا، دھیان سے چلیں۔",
    )


def format_network_lost() -> UrduSpeechText:
    """Static safety alert when ESP32-CAM stream drops."""
    return UrduSpeechText(
        roman_urdu="Camera band ho gaya hai, zara ruk jayein.",
        urdu_tts="کیمرہ بند ہو گیا ہے، ذرا رک جائیں۔",
    )


def format_camera_reconnected() -> UrduSpeechText:
    """Calm everyday status update when ESP32-CAM stream reconnects cleanly."""
    return UrduSpeechText(
        roman_urdu="Camera wapas chal gaya hai, dhyan se chalein.",
        urdu_tts="کیمرہ واپس چل گیا ہے، دھیان سے چلیں۔",
    )


def format_stale_camera_warning() -> UrduSpeechText:
    """Safety alert when camera frames are frozen or too old for walking guidance."""
    return UrduSpeechText(
        roman_urdu="Camera atak gaya hai, zara ruk jayein.",
        urdu_tts="کیمرہ اٹک گیا ہے، ذرا رک جائیں۔",
    )


def format_progressive_guidance(
    label: str,
    zone: str,
    band: str,
    estimated_steps: Optional[int],
    approaching: bool,
    stage: str = "standard",
    direction_confident: bool = True,
) -> UrduSpeechText:
    """Format calm, timely step-by-step Roman Urdu guidance for one primary object/landmark.

    `stage`:
      - "stop": immediate stop alert
      - "slow": approaching / slow down warning
      - "step_up": confirmed footpath edge after user paused
      - "standard": calm informational / early awareness
    """
    key = label.strip().lower()
    rnoun, unoun, is_pl = _noun_pair(key, 1)
    rverb = "hain" if is_pl else "hai"
    uverb = "ہیں" if is_pl else "ہے"

    # Special verified footpath / curb progressive flow
    if key in {"footpath", "curb", "footpath edge"}:
        if stage == "step_up":
            return UrduSpeechText(
                roman_urdu="Aram se qadam utha kar footpath par charh jayein.",
                urdu_tts="آرام سے قدم اٹھا کر فٹ پاتھ پر چڑھ جائیں۔",
            )
        if stage == "stop" or key in {"curb", "footpath edge"} and band == "immediate":
            return UrduSpeechText(
                roman_urdu="Ruk jayein, samne footpath ka kinara hai.",
                urdu_tts="رک جائیں، سامنے فٹ پاتھ کا کنارہ ہے۔",
            )
        if stage == "slow" or (band == "near" and approaching):
            return UrduSpeechText(
                roman_urdu="Footpath paas hai, aram se chalein.",
                urdu_tts="فٹ پاتھ پاس ہے، آرام سے چلیں۔",
            )
        if estimated_steps and estimated_steps in ROMAN_NUM:
            return UrduSpeechText(
                roman_urdu=f"Taqreeban {ROMAN_NUM[estimated_steps]} qadam aagay footpath hai.",
                urdu_tts=f"تقریباً {URDU_NUM[estimated_steps]} قدم آگے فٹ پاتھ ہے۔",
            )
        return UrduSpeechText(
            roman_urdu="Samne footpath hai.",
            urdu_tts="سامنے فٹ پاتھ ہے۔",
        )

    # Immediate stop alert for critical obstacle directly ahead
    if stage == "stop":
        if zone == "center" or not direction_confident:
            return UrduSpeechText(
                roman_urdu=f"Ruk jayein, bilkul samne {rnoun} {rverb}.",
                urdu_tts=f"رک جائیں، بالکل سامنے {unoun} {uverb}۔",
            )
        rdir, udir = _direction_pair(zone, direction_confident)
        return UrduSpeechText(
            roman_urdu=f"Ruk jayein, {rdir} bilkul paas {rnoun} {rverb}.",
            urdu_tts=f"رک جائیں، {udir} بالکل پاس {unoun} {uverb}۔",
        )

    # Approaching / slow down early warning (~2 steps)
    if stage == "slow":
        if zone == "center" and estimated_steps in (1, 2, 3):
            rn = ROMAN_NUM[estimated_steps]
            un = URDU_NUM[estimated_steps]
            return UrduSpeechText(
                roman_urdu=f"Taqreeban {rn} qadam aagay {rnoun} {rverb}, aram se chalein.",
                urdu_tts=f"تقریباً {un} قدم آگے {unoun} {uverb}، آرام سے چلیں۔",
            )
        rdir, udir = _direction_pair(zone, direction_confident)
        return UrduSpeechText(
            roman_urdu=f"{rdir.capitalize()} paas {rnoun} {rverb}, aram se chalein.",
            urdu_tts=f"{udir} پاس {unoun} {uverb}، آرام سے چلیں۔",
        )

    # Standard calm awareness in everyday spoken Urdu
    if zone == "center":
        if estimated_steps in (1, 2, 3, 4):
            rn = ROMAN_NUM[estimated_steps]
            un = URDU_NUM[estimated_steps]
            return UrduSpeechText(
                roman_urdu=f"Taqreeban {rn} qadam aagay {rnoun} {rverb}.",
                urdu_tts=f"تقریباً {un} قدم آگے {unoun} {uverb}۔",
            )
        if band in ("immediate", "near"):
            return UrduSpeechText(
                roman_urdu=f"Samne paas {rnoun} {rverb}.",
                urdu_tts=f"سامنے پاس {unoun} {uverb}۔",
            )
        if band == "medium":
            return UrduSpeechText(
                roman_urdu=f"Thora aagay {rnoun} {rverb}.",
                urdu_tts=f"تھوڑا آگے {unoun} {uverb}۔",
            )
        return UrduSpeechText(
            roman_urdu=f"Aagay door {rnoun} {rverb}.",
            urdu_tts=f"آگے دور {unoun} {uverb}۔",
        )

    rdir, udir = _direction_pair(zone, direction_confident)
    if band in ("immediate", "near"):
        return UrduSpeechText(
            roman_urdu=f"{rdir.capitalize()} paas {rnoun} {rverb}.",
            urdu_tts=f"{udir} پاس {unoun} {uverb}۔",
        )
    return UrduSpeechText(
        roman_urdu=f"{rdir.capitalize()} {rnoun} {rverb}.",
        urdu_tts=f"{udir} {unoun} {uverb}۔",
    )


# Strict clause caps & predictable blind-navigation speech sequence order
MAX_CLAUSES_BY_PRIORITY: Dict[int, int] = {
    0: 1,  # CRITICAL: ultra-short single immediate stop command
    1: 2,  # WARNING: primary hazard + concise companion clause
    2: 3,  # NAVIGATION: up to 3 prioritized items
    3: 3,  # INFO: up to 3 items
}
ZONE_SPEECH_ORDER: Dict[str, int] = {"center": 0, "left": 1, "right": 2}
BAND_SPEECH_ORDER: Dict[str, int] = {"immediate": 0, "near": 1, "medium": 2, "far": 3}


def sort_entries_for_speech(
    entries: List[Tuple[str, str, int, str, Optional[int], bool]],
) -> List[Tuple[str, str, int, str, Optional[int], bool]]:
    """Order multi-object entries predictably: closest band first, then center -> left -> right."""
    return sorted(
        entries,
        key=lambda e: (
            BAND_SPEECH_ORDER.get(e[3], 3),
            ZONE_SPEECH_ORDER.get(e[1], 3),
        ),
    )


def format_multi_object_navigation(
    entries: List[Tuple[str, str, int, str, Optional[int], bool]],
    max_clauses: int = 3,
    preserve_order: bool = True,
) -> UrduSpeechText:
    """Combine up to `max_clauses` prioritized objects into ONE calm, ordered Roman Urdu + Urdu sentence.

    Each entry tuple is:
        (label, zone, count, proximity_band, estimated_steps, direction_confident)
    When `preserve_order=False`, entries are automatically ordered closest -> center -> left -> right.
    """
    if not entries:
        return UrduSpeechText("", "")

    ordered = list(entries) if preserve_order else sort_entries_for_speech(entries)
    cap = max(1, min(3, int(max_clauses)))
    ordered = ordered[:cap]

    if len(ordered) == 1:
        lbl, zone, cnt, band, steps, dconf = ordered[0]
        if cnt <= 1:
            return format_progressive_guidance(
                label=lbl,
                zone=zone,
                band=band,
                estimated_steps=steps,
                approaching=False,
                stage="standard",
                direction_confident=dconf,
            )

    r_clauses: List[str] = []
    u_clauses: List[str] = []

    for lbl, zone, cnt, band, steps, dconf in ordered:
        rnoun, unoun, is_pl = _noun_pair(lbl, cnt)
        rverb = "hain" if is_pl else "hai"
        uverb = "ہیں" if is_pl else "ہے"

        if zone == "center" and dconf:
            if steps in (1, 2, 3, 4):
                rn, un = ROMAN_NUM[steps], URDU_NUM[steps]
                r_clauses.append(f"taqreeban {rn} qadam aagay {rnoun} {rverb}")
                u_clauses.append(f"تقریباً {un} قدم آگے {unoun} {uverb}")
            else:
                r_clauses.append(f"samne {rnoun} {rverb}")
                u_clauses.append(f"سامنے {unoun} {uverb}")
        else:
            rdir, udir = _direction_pair(zone, dconf)
            if band in ("immediate", "near"):
                r_clauses.append(f"{rdir} paas {rnoun} {rverb}")
                u_clauses.append(f"{udir} پاس {unoun} {uverb}")
            else:
                r_clauses.append(f"{rdir} {rnoun} {rverb}")
                u_clauses.append(f"{udir} {unoun} {uverb}")

    if len(r_clauses) == 1:
        r_text = r_clauses[0][0].upper() + r_clauses[0][1:] + "."
        u_text = u_clauses[0] + "۔"
    elif len(r_clauses) == 2:
        r_text = r_clauses[0][0].upper() + r_clauses[0][1:] + ", aur " + r_clauses[1] + "."
        u_text = u_clauses[0] + "، اور " + u_clauses[1] + "۔"
    else:
        r_text = r_clauses[0][0].upper() + r_clauses[0][1:] + ", " + r_clauses[1] + ", aur " + r_clauses[2] + "."
        u_text = u_clauses[0] + "، " + u_clauses[1] + "، اور " + u_clauses[2] + "۔"

    return UrduSpeechText(roman_urdu=r_text, urdu_tts=u_text)


def compose_warning_with_companions(
    primary: UrduSpeechText,
    companion_entries: List[Tuple[str, str, int, str, Optional[int], bool]],
    max_companions: int = 2,
) -> UrduSpeechText:
    """Keep the urgent primary warning FIRST, then append concise companion clauses cleanly."""
    if not companion_entries or max_companions <= 0:
        return primary

    ordered = sort_entries_for_speech(companion_entries)[: max(1, min(2, int(max_companions)))]
    r_parts: List[str] = []
    u_parts: List[str] = []
    for lbl, zone, cnt, band, _steps, dconf in ordered:
        rnoun, unoun, is_pl = _noun_pair(lbl, cnt)
        rdir, udir = _direction_pair(zone, dconf)
        # Compact side label so warning stays crisp and well under word cap
        short_rdir = rdir.replace(" taraf", "") if zone in ("left", "right") and dconf else rdir
        short_udir = udir.replace(" طرف", "") if zone in ("left", "right") and dconf else udir
        r_parts.append(f"{short_rdir} {rnoun}")
        u_parts.append(f"{short_udir} {unoun}")

    if not r_parts:
        return primary
    if len(r_parts) == 1:
        r_tail = r_parts[0][0].upper() + r_parts[0][1:] + " bhi hai."
        u_tail = u_parts[0] + " بھی ہے۔"
    else:
        r_tail = r_parts[0][0].upper() + r_parts[0][1:] + " aur " + r_parts[1] + " bhi hain."
        u_tail = u_parts[0] + " اور " + u_parts[1] + " بھی ہیں۔"

    return UrduSpeechText(
        roman_urdu=f"{primary.roman_urdu} {r_tail}".strip(),
        urdu_tts=f"{primary.urdu_tts} {u_tail}".strip(),
    )


# Grammatical gender (feminine in Urdu -> "aa rahi hai" / "guzar rahi hai" / "rok rahi hai")
FEMININE_URDU_LABELS = {
    "car",
    "motorcycle",
    "bicycle",
    "bus",
    "wall",
    "crossing",
    "chair",
    "dining table",
    "table",
    "cabinet",
    "bottle",
    "book",
    "cat",
    "cow",
    "cart",
    "umbrella",
    "rukawat",
}


def format_scene_graph_guidance(
    label: str,
    zone: str,
    band: str,
    estimated_steps: Optional[int],
    motion_state: str,
    stage: str = "standard",
    direction_confident: bool = True,
) -> UrduSpeechText:
    """Concise, motion-aware Roman Urdu + Piper-tuned Urdu guidance driven by the Temporal Scene Graph.

    Designed for low audio duty cycle (<2s typical clips) and clear actionability:
    - `approaching_user`: tells user the hazard is coming toward them
    - `crossing_path`: tells user from which side it is crossing
    - `blocking_stationary`: tells user an obstacle is blocking ahead
    """
    key = label.strip().lower()
    rnoun, unoun, is_pl = _noun_pair(key, 1)
    is_fem = key in FEMININE_URDU_LABELS

    if is_pl:
        r_come, u_come = ("aa rahi hain", "آ رہی ہیں")
        r_cross, u_cross = ("guzar rahi hain", "گزر رہی ہیں")
        rverb, uverb = ("hain", "ہیں")
    elif is_fem:
        r_come, u_come = ("aa rahi hai", "آ رہی ہے")
        r_cross, u_cross = ("guzar rahi hai", "گزر رہی ہے")
        rverb, uverb = ("hai", "ہے")
    else:
        r_come, u_come = ("aa raha hai", "آ رہا ہے")
        r_cross, u_cross = ("guzar raha hai", "گزر رہا ہے")
        rverb, uverb = ("hai", "ہے")

    # Verified footpath / curb flow delegates directly to progressive guidance
    if key in {"footpath", "curb", "footpath edge"}:
        return format_progressive_guidance(
            label=key,
            zone=zone,
            band=band,
            estimated_steps=estimated_steps,
            approaching=(motion_state == "approaching_user"),
            stage=stage,
            direction_confident=direction_confident,
        )

    if stage == "stop":
        if zone == "center" or not direction_confident:
            return UrduSpeechText(
                roman_urdu=f"Ruk jayein, bilkul samne {rnoun} {rverb}.",
                urdu_tts=f"رک جائیں، بالکل سامنے {unoun} {uverb}۔",
            )
        rdir, udir = _direction_pair(zone, direction_confident)
        return UrduSpeechText(
            roman_urdu=f"Ruk jayein, {rdir} bilkul paas {rnoun} {rverb}.",
            urdu_tts=f"رک جائیں، {udir} بالکل پاس {unoun} {uverb}۔",
        )

    if motion_state == "crossing_path" and direction_confident and zone in ("left", "right"):
        rside, uside = ("Baayein se", "بائیں سے") if zone == "left" else ("Daayein se", "دائیں سے")
        if stage == "slow":
            return UrduSpeechText(
                roman_urdu=f"{rside} {rnoun} {r_cross}, zara ruk jayein.",
                urdu_tts=f"{uside} {unoun} {u_cross}، ذرا رک جائیں۔",
            )
        return UrduSpeechText(
            roman_urdu=f"{rside} {rnoun} {r_cross}.",
            urdu_tts=f"{uside} {unoun} {u_cross}۔",
        )

    if motion_state == "approaching_user":
        if zone == "center" or not direction_confident:
            if stage == "slow":
                return UrduSpeechText(
                    roman_urdu=f"Samne se {rnoun} {r_come}, aram se chalein.",
                    urdu_tts=f"سامنے سے {unoun} {u_come}، آرام سے چلیں۔",
                )
            return UrduSpeechText(
                roman_urdu=f"Samne se {rnoun} {r_come}.",
                urdu_tts=f"سامنے سے {unoun} {u_come}۔",
            )
        rside, uside = ("Baayein se", "بائیں سے") if zone == "left" else ("Daayein se", "دائیں سے")
        return UrduSpeechText(
            roman_urdu=f"{rside} {rnoun} {r_come}.",
            urdu_tts=f"{uside} {unoun} {u_come}۔",
        )

    if stage == "slow":
        if zone == "center" and estimated_steps in (1, 2, 3):
            rn, un = ROMAN_NUM[estimated_steps], URDU_NUM[estimated_steps]
            return UrduSpeechText(
                roman_urdu=f"Taqreeban {rn} qadam aagay {rnoun} {rverb}, aram se chalein.",
                urdu_tts=f"تقریباً {un} قدم آگے {unoun} {uverb}، آرام سے چلیں۔",
            )
        rdir, udir = _direction_pair(zone, direction_confident)
        return UrduSpeechText(
            roman_urdu=f"{rdir.capitalize()} paas {rnoun} {rverb}, aram se chalein.",
            urdu_tts=f"{udir} پاس {unoun} {uverb}، آرام سے چلیں۔",
        )

    # Concise standard awareness in everyday Pakistani Urdu
    if zone == "center":
        if estimated_steps in (1, 2, 3, 4):
            rn, un = ROMAN_NUM[estimated_steps], URDU_NUM[estimated_steps]
            return UrduSpeechText(
                roman_urdu=f"Taqreeban {rn} qadam aagay {rnoun} {rverb}.",
                urdu_tts=f"تقریباً {un} قدم آگے {unoun} {uverb}۔",
            )
        if band in ("immediate", "near"):
            rdir, udir = ("Samne paas", "سامنے پاس") if direction_confident else ("Aagay paas", "آگے پاس")
            return UrduSpeechText(
                roman_urdu=f"{rdir} {rnoun} {rverb}.",
                urdu_tts=f"{udir} {unoun} {uverb}۔",
            )
        if band == "medium":
            return UrduSpeechText(
                roman_urdu=f"Thora aagay {rnoun} {rverb}.",
                urdu_tts=f"تھوڑا آگے {unoun} {uverb}۔",
            )
        return UrduSpeechText(
            roman_urdu=f"Aagay door {rnoun} {rverb}.",
            urdu_tts=f"آگے دور {unoun} {uverb}۔",
        )

    rdir, udir = _direction_pair(zone, direction_confident)
    if band in ("immediate", "near"):
        return UrduSpeechText(
            roman_urdu=f"{rdir.capitalize()} paas {rnoun} {rverb}.",
            urdu_tts=f"{udir} پاس {unoun} {uverb}۔",
        )
    return UrduSpeechText(
        roman_urdu=f"{rdir.capitalize()} {rnoun} {rverb}.",
        urdu_tts=f"{udir} {unoun} {uverb}۔",
    )
