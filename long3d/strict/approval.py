"""Generators that must not ship until the owner has approved them.

A word listed here is built with the stored picture instead (a logged, counted repeat). Approving a word means adding its name
on its own line to ``approved_words.txt`` next to this file; nothing else changes.
"""
from __future__ import annotations

from pathlib import Path

PENDING_REVIEW: dict[str, str] = {
    "dog": "animal contact sheet awaiting approval",
    "cat": "animal contact sheet awaiting approval",
    "nose": "visual check pending",
    "volcano": "visual check pending",
    "drum": "identity and visual check pending",
    "zipper": "identity and visual check pending",
}
APPROVED_FILE = Path(__file__).with_name("approved_words.txt")


def approved_words() -> set[str]:
    if not APPROVED_FILE.is_file():
        return set()
    return {line.strip().casefold() for line in APPROVED_FILE.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")}


def reason_blocked(word: str) -> str | None:
    key = word.casefold()
    return None if key in approved_words() else PENDING_REVIEW.get(key)


def enabled(word: str) -> bool:
    return reason_blocked(word) is None
