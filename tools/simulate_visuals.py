"""Simulate many videos' worth of generated visual elements (no rendering) and report repeats per element kind.

Per video: 1 stage, 3 ambient icons, then for each of 35 scenes: 1 badge icon, 2 letters (capital and small) and, for words that have a
generator, 1 object. Objects, letters and stages are checked against ALL earlier ones; icons against the last 300 videos.

Usage: python tools/simulate_visuals.py [videos]
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import string
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from long3d.strict.look import available_fonts, draw_letter, draw_stage  # noqa: E402
from long3d.strict.objects import GENERATORS, draw_object  # noqa: E402
from long3d.strict.registry import ROLLING_PREFIXES, VideoReport, VisualRegistry, popcount  # noqa: E402
from long3d.strict.scene_assets import AMBIENT_FAMILIES, ICON_FAMILIES  # noqa: E402
from long3d.strict.shapes import draw_shape  # noqa: E402

SCENES = 35
PLAYABLE_WORDS = 125


def group(kind: str) -> str:
    return kind.split(":")[0]


def video(registry: VisualRegistry, rng: random.Random, report: VideoReport, fonts: list[Path], word_share: float) -> dict[str, int]:
    registry.begin_video()
    made: Counter = Counter()
    report.add(draw_stage(registry, rng)[0])
    made["stage"] += 1
    for family in rng.sample(AMBIENT_FAMILIES, 3):
        report.add(draw_shape(registry, rng, family)[0])
        made["shape"] += 1
    words = sorted(GENERATORS)
    for scene in range(SCENES):
        report.add(draw_shape(registry, rng, ICON_FAMILIES[scene % len(ICON_FAMILIES)])[0])
        made["shape"] += 1
        char = rng.choice(string.ascii_uppercase)
        for c in (char, char.lower()):
            report.add(draw_letter(registry, rng, c, fonts)[0])
            made["letter"] += 1
        if rng.random() < word_share:
            got = draw_object(registry, rng, rng.choice(words))
            if got is not None:
                report.add(got[0])
                report.generated_objects += 1
                made["object"] += 1
    return made


def verify(registry: VisualRegistry) -> dict:
    """Independent brute-force check of the stored hashes: exact duplicates and pairs within 4 bits, per kind."""
    near = dup = 0
    for name, store in registry.kinds.items():
        hashes = np.asarray(store.hashes, dtype=np.uint64)
        dup += len(hashes) - len(np.unique(hashes))
        for start in range(0, len(hashes), 2000):
            block = hashes[start:start + 2000]
            for i, value in enumerate(block):
                limit = start + i
                if limit:
                    near += int(np.sum(popcount(hashes[:limit] ^ value) <= 4))
    return {"hash_collisions_within_4_bits": near, "duplicate_hashes": dup}


def simulate(videos: int, seed: int = 1, verbose: bool = True, fonts: list[Path] | None = None) -> dict:
    registry = VisualRegistry()
    rng = random.Random(seed)
    fonts = fonts or available_fonts()
    share = len(GENERATORS) / PLAYABLE_WORDS * 0.5
    total = VideoReport()
    made: Counter = Counter()
    started = time.time()
    for n in range(videos):
        report = VideoReport()
        made.update(video(registry, rng, report, fonts, share))
        for key in ("generated", "draws", "retries", "relaxations", "repeat_fallbacks", "generated_objects"):
            setattr(total, key, getattr(total, key) + getattr(report, key))
        if verbose and (n + 1) % 25 == 0:
            so_far: Counter = Counter()
            for kind, count in registry.repeats.items():
                so_far[group(kind)] += count
            print(f"  {n + 1} videos, {time.time() - started:.0f}s, repeats so far {dict(so_far)} of {dict(made)}", flush=True)
    by_group: Counter = Counter()
    for kind, count in registry.repeats.items():
        by_group[group(kind)] += count
    result = verify(registry)
    result.update({
        "videos": videos, "seconds": round(time.time() - started, 1), "elements_per_video": round(sum(made.values()) / videos, 1), "elements": dict(made),
        "repeats_by_kind": {g: by_group.get(g, 0) for g in ("stage", "letter", "object", "shape")},
        "repeat_rate_by_kind": {g: round(by_group.get(g, 0) / max(made[g], 1), 4) for g in ("stage", "letter", "object", "shape")},
        "relaxations": total.relaxations, "total_repeats": sum(registry.repeats.values()), "retries_per_video": round(total.retries / videos, 1),
        "worst_kinds": sorted(registry.repeats.items(), key=lambda kv: -kv[1])[:10],
        "identity": {w: f"{v[0] - v[1]}/{v[0]}" for w, v in sorted(registry.identity.items()) if v[1]},
        "rolling_window_videos": 300, "rolling_kinds": list(ROLLING_PREFIXES),
    })
    return result


if __name__ == "__main__":
    result = simulate(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
    for key, value in result.items():
        print(f"{key}: {value}")
