"""Natural multi-object Pakistani Urdu sentence generator for BlindAssist.

Combines multiple detected objects in the same scene into ONE smooth,
natural, connected Urdu sentence grouped by horizontal zone
(center -> left -> right) so announcements never sound choppy or broken.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

# (singular_urdu, plural_urdu, is_plural_verb_for_single)
URDU_LABELS: Dict[str, Tuple[str, str]] = {
    "person": ("شخص", "لوگ"),
    "chair": ("کرسی", "کرسیاں"),
    "dining table": ("میز", "میزیں"),
    "couch": ("صوفہ", "صوفے"),
    "bed": ("بستر", "بستر"),
    "bottle": ("بوتل", "بوتلیں"),
    "cup": ("کپ", "کپ"),
    "bowl": ("پیالہ", "پیالے"),
    "wine glass": ("گلاس", "گلاس"),
    "cell phone": ("موبائل", "موبائل"),
    "laptop": ("لیپ ٹاپ", "لیپ ٹاپ"),
    "keyboard": ("کی بورڈ", "کی بورڈ"),
    "mouse": ("ماؤس", "ماؤس"),
    "tv": ("ٹی وی", "ٹی وی"),
    "remote": ("ریموٹ", "ریموٹ"),
    "book": ("کتاب", "کتابیں"),
    "backpack": ("بیگ", "بیگ"),
    "handbag": ("ہینڈ بیگ", "ہینڈ بیگ"),
    "suitcase": ("سوٹ کیس", "سوٹ کیس"),
    "door": ("دروازہ", "دروازے"),
    "potted plant": ("پودا", "پودے"),
    "clock": ("گھڑی", "گھڑیاں"),
    "refrigerator": ("فریج", "فریج"),
    "microwave": ("مائیکرو ویو", "مائیکرو ویو"),
    "oven": ("اوون", "اوون"),
    "toaster": ("ٹوسٹر", "ٹوسٹر"),
    "sink": ("سنک", "سنک"),
    "toilet": ("ٹوائلٹ", "ٹوائلٹ"),
    "car": ("گاڑی", "گاڑیاں"),
    "motorcycle": ("موٹر سائیکل", "موٹر سائیکلیں"),
    "bicycle": ("سائیکل", "سائیکلیں"),
    "bus": ("بس", "بسیں"),
    "truck": ("ٹرک", "ٹرک"),
    "bench": ("بینچ", "بینچ"),
    "dog": ("کتا", "کتے"),
    "cat": ("بلی", "بلیاں"),
    "bird": ("پرندہ", "پرندے"),
    "umbrella": ("چھتری", "چھتریاں"),
    "knife": ("چاقو", "چاقو"),
    "fork": ("کانٹا", "کانٹے"),
    "spoon": ("چمچ", "چمچ"),
    "scissors": ("قینچی", "قینچیاں"),
    "vase": ("گلدان", "گلدان"),
    "toothbrush": ("ٹوتھ برش", "ٹوتھ برش"),
    "hair drier": ("ہیئر ڈرائر", "ہیئر ڈرائر"),
    "tie": ("ٹائی", "ٹائیاں"),
    "teddy bear": ("کھلونا", "کھلونے"),
    "sandwich": ("سینڈوچ", "سینڈوچ"),
    "pizza": ("پیزا", "پیزا"),
    "cake": ("کیک", "کیک"),
    "apple": ("سیب", "سیب"),
    "banana": ("کیلا", "کیلے"),
    "orange": ("مالٹا", "مالٹے"),
    "sports ball": ("گیند", "گیندیں"),
}

URDU_NUMBERS: Dict[int, str] = {
    1: "ایک",
    2: "دو",
    3: "تین",
    4: "چار",
    5: "پانچ",
    6: "چھ",
    7: "سات",
    8: "آٹھ",
}

ZONE_PHRASES_URDU: Dict[str, str] = {
    "center": "آپ کے سامنے",
    "left": "بائیں طرف",
    "right": "دائیں طرف",
}

ZONE_ORDER = ("center", "left", "right")


def _noun_phrase_urdu(label: str, count: int) -> Tuple[str, bool]:
    """Return (Urdu noun phrase with count, is_plural)."""
    key = label.strip().lower()
    singular, plural = URDU_LABELS.get(key, (key, key))
    if count <= 1:
        return f"ایک {singular}", False
    num = URDU_NUMBERS.get(count, str(count))
    return f"{num} {plural}", True


def _join_urdu_items(phrases: List[str]) -> str:
    """Join noun phrases naturally in Urdu using ، and اور."""
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]} اور {phrases[1]}"
    return "، ".join(phrases[:-1]) + f" اور {phrases[-1]}"


def format_urdu_announcement(items: List[Tuple[str, str, int]]) -> str:
    """Combine multiple (label, zone, count) detections into ONE natural Urdu sentence.

    Preserves the priority order of zones based on the first appearance of each zone
    in `items` (e.g. if an urgent hazard is in center, center is spoken first; within
    each zone, higher-priority items come first).
    """
    if not items:
        return ""

    by_zone: Dict[str, List[Tuple[str, int]]] = {}
    zone_order_seen: List[str] = []
    for label, zone, count in items:
        if zone not in by_zone:
            zone_order_seen.append(zone)
        by_zone.setdefault(zone, []).append((label, count))

    # Ensure center leads when present, followed by remaining zones in priority order
    ordered_zones = [z for z in ZONE_ORDER if z in by_zone]
    for z in zone_order_seen:
        if z not in ordered_zones:
            ordered_zones.append(z)

    clauses: List[str] = []
    for zone in ordered_zones:
        zone_items = by_zone.get(zone)
        if not zone_items:
            continue
        where = ZONE_PHRASES_URDU.get(zone, "آپ کے سامنے")
        phrases: List[str] = []
        any_plural = False
        for label, count in zone_items:
            phrase, is_plural = _noun_phrase_urdu(label, count)
            phrases.append(phrase)
            if is_plural:
                any_plural = True
        joined = _join_urdu_items(phrases)
        # Multiple items or plural noun -> "ہیں", single item -> "ہے"
        verb = "ہیں" if (any_plural or len(phrases) > 1) else "ہے"
        clauses.append(f"{where} {joined} {verb}")

    if not clauses:
        return ""
    if len(clauses) == 1:
        return clauses[0] + "۔"
    if len(clauses) == 2:
        return f"{clauses[0]}، اور {clauses[1]}۔"
    return "، ".join(clauses[:-1]) + f"، اور {clauses[-1]}۔"
