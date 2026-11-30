"""Simulate many videos' worth of generated visual elements (no rendering) and verify the registry guarantees.

Usage: python tools/simulate_visuals.py [videos]
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from long3d.strict.objects import GENERATORS, draw_object  # noqa: E402
from long3d.strict.registry import VideoReport, VisualRegistry, popcount  # noqa: E402
from long3d.strict.scene_assets import AMBIENT_FAMILIES, ICON_FAMILIES  # noqa: E402
from long3d.strict.shapes import draw_shape  # noqa: E402

WORDS = sorted(GENERATORS)
SCENES = 35


def video(registry: VisualRegistry, rng: random.Random, report: VideoReport) -> int:
    """One video's elements: 3 ambient shapes, one badge icon and one object per scene (objects only where a generator exists)."""
    count = 0
    for family in rng.sample(AMBIENT_FAMILIES, 3):
        report.add(draw_shape(registry, rng, family)[0])
        count += 1
    for scene in range(SCENES):
        report.add(draw_shape(registry, rng, ICON_FAMILIES[scene % len(ICON_FAMILIES)])[0])
        count += 1
        if rng.random() < 0.15:   # about 5 of 35 scenes are words that have a generator today
            got = draw_object(registry, rng, rng.choice(WORDS))
            report.add(got[0])
            report.generated_objects += 1
            count += 1
    return count


def verify(registry: VisualRegistry) -> dict:
    """Independent brute-force check: no repeated exact hash and no two hashes within 4 bits, per kind."""
    collisions = duplicates = 0
    for name, store in registry.kinds.items():
        hashes = np.asarray(store.hashes, dtype=np.uint64)
        duplicates += len(hashes) - len(np.unique(hashes))
        for start in range(0, len(hashes), 2000):
            block = hashes[start:start + 2000]
            for i, value in enumerate(block):
                limit = start + i
                if limit == 0:
                    continue
                dist = popcount(hashes[:limit] ^ value)
                collisions += int(np.sum(dist <= 4))
    return {"hash_collisions_within_4_bits": collisions, "duplicate_hashes": duplicates, "kinds": len(registry.kinds), "elements": sum(len(s) for s in registry.kinds.values())}


def simulate(videos: int, seed: int = 1, verbose: bool = True) -> dict:
    registry = VisualRegistry()
    rng = random.Random(seed)
    total = VideoReport()
    per_video = []
    started = time.time()
    for n in range(videos):
        report = VideoReport()
        video(registry, rng, report)
        per_video.append(report.summary())
        for key in ("generated", "draws", "retries", "relaxations", "repeat_fallbacks", "generated_objects"):
            setattr(total, key, getattr(total, key) + getattr(report, key))
        if verbose and (n + 1) % 250 == 0:
            print(f"  {n + 1} videos, {total.generated} elements, {time.time() - started:.0f}s, relaxations {total.relaxations}, repeats {total.repeat_fallbacks}", flush=True)
    result = verify(registry)
    result.update({"videos": videos, "seconds": round(time.time() - started, 1), **total.summary(),
                   "retries_per_video": round(total.retries / videos, 2), "elements_per_video": round(total.generated / videos, 1),
                   "per_kind": dict(Counter({k: len(v) for k, v in registry.kinds.items()}))})
    return result


if __name__ == "__main__":
    print(simulate(int(sys.argv[1]) if len(sys.argv) > 1 else 5000))
