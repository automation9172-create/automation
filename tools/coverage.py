"""Generator coverage: 'generated and passing / playable words', in the order the planner uses the words most.

A word counts only if it has a generator, is not waiting for the owner's approval, and passes its identity rules on at least
90% of 30 builds. Usage: python tools/coverage.py [project_root]
"""
from __future__ import annotations

import json
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import logging  # noqa: E402

logging.disable(logging.CRITICAL)

from long3d.strict import approval, identity  # noqa: E402
from long3d.strict.objects import GENERATORS  # noqa: E402

BUILDS = 30
PASS_RATE = 0.9


def playable_words(project: Path) -> list[str]:
    """Words with both a picture and a teacher voice recording (what the planner can actually use)."""
    pictures = {re.sub(r"[\d_ -]+$", "", f.stem.casefold()) for f in (project / "assets" / "real_png").glob("*/*.png")}
    voiced = {re.sub(r"[\d_ -]+$", "", f.stem.casefold()) for f in (project / "assets" / "voices" / "teacher").glob("*/*.*")}
    return sorted(pictures & voiced)


def usage_order(project: Path) -> dict[str, int]:
    """How often the planner has used each word (the originality ledger's object counts)."""
    path = project / ".phonics_work" / "content_history.json"
    if not path.is_file():
        return {}
    counts: dict[str, int] = {}
    for key, value in json.loads(path.read_text(encoding="utf-8")).get("usage_counts", {}).get("objects", {}).items():
        name = re.sub(r"[^a-z0-9]+", "_", Path(key).stem.casefold()).strip("_")
        counts[name] = counts.get(name, 0) + int(value)
    return counts


def identity_rate(word: str) -> float:
    rng = random.Random(7)
    ok = 0
    for _ in range(BUILDS):
        out = GENERATORS[word](rng)
        ok += not identity.check(word, out[0], out[2] if len(out) > 2 else None)
    return ok / BUILDS


def main() -> None:
    project = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT
    words = playable_words(project)
    counts = usage_order(project)
    passing, pending, failing, missing = [], [], [], []
    for word in words:
        if word not in GENERATORS:
            missing.append(word)
        elif not approval.enabled(word):
            pending.append((word, approval.reason_blocked(word)))
        elif identity_rate(word) < PASS_RATE:
            failing.append((word, round(identity_rate(word), 2)))
        else:
            passing.append(word)
    print(f"generated and passing: {len(passing)} / {len(words)}")
    print(f"pending review (use the stored picture): {pending}")
    print(f"generator fails identity (use the stored picture): {failing}")
    print("next words to build, most used first:", [(w, counts.get(w, 0)) for w in sorted(missing, key=lambda w: (-counts.get(w, 0), w))][:24])


if __name__ == "__main__":
    main()
