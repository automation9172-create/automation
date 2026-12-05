"""Lesson formats: what a video teaches, built only from the recorded teacher/student words.

A channel of identical A-Z runs reads as mass-produced even when every frame differs, so each video picks one of several
lesson shapes (letter order, letter range, words per letter, word theme).  No new narration is needed: every format is a
different selection and order of the same recorded words.  Titles (titles.txt) and thumbnails (assets/thumbnails) are the
channel's own and all show A for Apple, so every format teaches A for Apple and they stay true.
"""
from __future__ import annotations

from dataclasses import dataclass

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VOWELS = "AEIOU"

# Word themes a format may filter on.  A theme needs several words for most letters, or its lessons repeat after a few
# videos (a food alphabet has only about three letters with two foods, so it is not offered).
THEMES: dict[str, frozenset[str]] = {}


@dataclass(frozen=True)
class LessonFormat:
    key: str
    letters: str              # letter order of one round
    words_per_letter: int = 1
    theme: str | None = None
    # Share of the A-Z originality distances this format must keep from earlier videos of the same format, after the
    # distances are scaled to its route length.  Themed lessons have fewer words to choose from per letter.
    strictness: float = 1.0
    minimum_letters: int = 1

    def words_for(self, letter: str, names: list[str]) -> list[str]:
        if self.theme is None:
            return names
        return [name for name in names if name in THEMES[self.theme]]


# Letters always run A to Z, in order, starting at A (children are learning the alphabet's order).
# Every format teaches all of A to Z and A for Apple: the channel's titles say A to Z and its thumbnails show A for
# Apple, and they must stay true.
FORMATS: dict[str, LessonFormat] = {fmt.key: fmt for fmt in (
    LessonFormat("classic", ALPHABET),
    LessonFormat("two_words", ALPHABET, words_per_letter=2),
    LessonFormat("three_words", ALPHABET, words_per_letter=3),
)}
DEFAULT_FORMAT = "classic"


def get_format(key: str | None) -> LessonFormat:
    return FORMATS.get(key or DEFAULT_FORMAT, FORMATS[DEFAULT_FORMAT])


def usable_letters(fmt: LessonFormat, names_by_letter: dict[str, list[str]]) -> str:
    """Letters of one round that have at least one word for this format, in the format's order."""
    return "".join(letter for letter in fmt.letters if fmt.words_for(letter, names_by_letter.get(letter, [])))


def available_formats(names_by_letter: dict[str, list[str]]) -> list[LessonFormat]:
    return [
        fmt for fmt in FORMATS.values()
        if len(usable_letters(fmt, names_by_letter)) >= fmt.minimum_letters and "apple" in fmt.words_for("A", names_by_letter.get("A", []))
    ]


def required_distance(configured: int, fmt_key: str | None, route_length: int) -> int:
    """A-Z thresholds apply unchanged to classic lessons; other formats scale them to their route and word choice."""
    fmt = get_format(fmt_key)
    if fmt.key == DEFAULT_FORMAT or configured <= 0:
        return configured
    return max(1, round(configured * route_length / 26 * fmt.strictness))
