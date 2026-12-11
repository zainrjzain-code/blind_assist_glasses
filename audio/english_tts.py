"""Modular English speech sentence formatter for BlindAssist (Phase 2)."""

from __future__ import annotations

from typing import Dict, List, Tuple

IRREGULAR_PLURALS: Dict[str, str] = {
    "person": "people",
    "mouse": "mice",
    "knife": "knives",
    "bench": "benches",
    "bus": "buses",
    "toothbrush": "toothbrushes",
    "wine glass": "wine glasses",
    "couch": "couches",
    "sandwich": "sandwiches",
    "scissors": "scissors",
    "skis": "skis",
}

NUMBER_WORDS: Dict[int, str] = {
    2: "Two",
    3: "Three",
    4: "Four",
    5: "Five",
}

ZONE_PHRASES_EN: Dict[str, str] = {
    "center": "in front of you",
    "left": "on your left",
    "right": "on your right",
}


PLURAL_ONLY_NOUNS = {"scissors", "skis"}


def _article_for(noun: str) -> str:
    return "An" if noun[:1].lower() in {"a", "e", "i", "o", "u"} else "A"


def pluralize_en(label: str, count: int) -> str:
    """Return singular or plural English noun phrase for count."""
    clean = label.strip().lower()
    if count <= 1:
        return clean
    if clean in IRREGULAR_PLURALS:
        return IRREGULAR_PLURALS[clean]
    if clean.endswith(("s", "x", "z", "ch", "sh")):
        return clean + "es"
    if clean.endswith("y") and len(clean) > 1 and clean[-2] not in "aeiou":
        return clean[:-1] + "ies"
    return clean + "s"


def format_english_clause(label: str, zone: str, count: int = 1) -> str:
    """Format a natural English spatial sentence for one object group."""
    where = ZONE_PHRASES_EN.get(zone, "in front of you")
    clean = label.strip().lower()
    if count <= 1:
        noun = pluralize_en(clean, 1)
        if clean in PLURAL_ONLY_NOUNS:
            return f"{noun.capitalize()} are {where}."
        return f"{_article_for(noun)} {noun} is {where}."
    num = NUMBER_WORDS.get(count, str(count))
    noun = pluralize_en(clean, count)
    return f"{num} {noun} are {where}."


def format_english_announcement(items: List[Tuple[str, str, int]]) -> str:
    """Combine up to N (label, zone, count) tuples into a natural English utterance."""
    if not items:
        return ""
    clauses = [format_english_clause(label, zone, count) for label, zone, count in items]
    return " ".join(clauses)
