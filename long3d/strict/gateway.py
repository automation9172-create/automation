"""The only place where a stored picture may be loaded for a visual.

Strict mode generates every visual at runtime. When no generator exists for a word, the stored picture is used as a logged,
counted repeat, and it goes through ``load_stored_picture`` so it is always reported. A static test fails the build if any
other render-path module loads an image for visuals.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .registry import VideoReport


def load_stored_picture(path: Path, reason: str, report: VideoReport | None = None) -> np.ndarray:
    """Load a stored picture as RGBA. Always reported as a repeat fallback."""
    if report is not None:
        report.stored_pictures += 1
        report.notes.append(f"stored picture used for {Path(path).stem}: {reason}")
    return np.asarray(Image.open(path).convert("RGBA"))
