"""Modular Roman Urdu sentence formatter for BlindAssist (Phase 2)."""

from __future__ import annotations

from typing import Dict, List, Tuple

ROMAN_URDU_LABELS: Dict[str, Tuple[str, str]] = {
    "person": ("shakhs", "log"),
    "chair": ("kursi", "kursiyan"),
    "door": ("darwaza", "darwazay"),
    "bottle": ("bottle", "bottles"),
    "cup": ("cup", "cups"),
    "cell phone": ("mobile", "mobiles"),
    "laptop": ("laptop", "laptops"),
    "book": ("kitaab", "kitabein"),
    "car": ("gaari", "gaariyan"),
    "bicycle": ("cycle", "cycles"),
    "motorcycle": ("motorcycle", "motorcycles"),
    "bus": ("bus", "busein"),
    "truck": ("truck", "trucks"),
    "dog": ("kutta", "kuttay"),
    "cat": ("billi", "billiyan"),
    "bench": ("bench", "benches"),
    "couch": ("sofa", "sofay"),
    "bed": ("bistar", "bistar"),
    "dining table": ("mez", "mezein"),
    "backpack": ("bag", "bags"),
    "suitcase": ("suitcase", "suitcases"),
    "tv": ("TV", "TV"),
    "keyboard": ("keyboard", "keyboards"),
    "mouse": ("mouse", "mouse"),
}

ROMAN_NUMBERS: Dict[int, str] = {
    2: "do",
    3: "teen",
    4: "char",
    5: "paanch",
}

ZONE_PHRASES_ROMAN: Dict[str, str] = {
    "center": "Aagay",
    "left": "Baayi taraf",
    "right": "Daayi taraf",
}


def format_roman_urdu_clause(label: str, zone: str, count: int = 1) -> str:
    """Format a natural Roman Urdu spatial sentence for one object group."""
    where = ZONE_PHRASES_ROMAN.get(zone, "Aagay")
    key = label.strip().lower()
    singular, plural = ROMAN_URDU_LABELS.get(key, (key, key))
    if count <= 1:
        return f"{where} aik {singular} hai."
    num = ROMAN_NUMBERS.get(count, str(count))
    return f"{where} {num} {plural} hain."


def format_roman_urdu_announcement(items: List[Tuple[str, str, int]]) -> str:
    """Combine (label, zone, count) groups into a natural Roman Urdu utterance."""
    if not items:
        return ""
    clauses = [format_roman_urdu_clause(label, zone, count) for label, zone, count in items]
    return " ".join(clauses)
