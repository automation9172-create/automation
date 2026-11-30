"""Footage policy for strict mode.

A footage slot may use only (a) a window of a clip that has never been shown before, or (b) our own generated 3D macro
shot of the object. A window is a (start, end) range inside one source clip; windows that overlap an earlier one are refused.
Reusing a window, a variant of it, or the least-recently-used clip is not allowed (the macro shot is used instead).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

STEP = 0.5


def source_key(path: Path) -> str:
    """Stable identity of a clip: provider clips keep their provider id in the file name."""
    return hashlib.sha1(f"{Path(path).name.casefold()}|{Path(path).stat().st_size}".encode()).hexdigest()[:16]


class FootageWindows:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.used: dict[str, list[list[float]]] = {}
        if self.path and self.path.is_file():
            try:
                self.used = json.loads(self.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.used = {}

    def fresh_start(self, key: str, clip_length: float, window: float) -> float | None:
        """First start time whose window overlaps no earlier window of this clip, or None if the clip is used up."""
        taken = self.used.get(key, [])
        start = 0.0
        while start + window <= clip_length + 1e-6:
            if all(start >= end or start + window <= begin for begin, end in taken):
                return round(start, 3)
            start += STEP
        return None

    def claim(self, key: str, start: float, window: float) -> None:
        self.used.setdefault(key, []).append([start, round(start + window, 3)])

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.used, separators=(",", ":")), encoding="utf-8")
