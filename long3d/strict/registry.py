"""Visual registry: every generated visual element is remembered so no later one repeats it.

An element is a genome vector plus the 64-bit difference hash of its rendered thumbnail. Before an element is used it must
be farther than a threshold from *all* earlier elements of its kind (not only the recent ones) and its hash must be more
than 4 bits from every earlier hash. If no candidate passes, more are drawn (up to 64), then the vector threshold is relaxed
in three logged steps. A hash within 4 bits or an identical genome is never accepted, except as a last, logged repeat when
nothing else exists.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
import logging
from pathlib import Path
import random
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

HAMMING_MIN = 5            # a candidate needs a distance of at least 5 bits (so "within 4" is rejected)
RELAX_STEPS = (1.0, 0.5, 0.25, 0.1)   # multipliers of the base threshold: step 0 is the full threshold
CANDIDATES = 8
MAX_DRAWS = 64
REBUILD_EVERY = 1500
_POP = np.array([bin(i).count("1") for i in range(1 << 16)], dtype=np.uint8)
logger = logging.getLogger("long3d.strict")


def hamming64(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def popcount(values: np.ndarray) -> np.ndarray:
    v = values.astype(np.uint64)
    return _POP[(v & 0xFFFF).astype(np.int64)] + _POP[((v >> 16) & 0xFFFF).astype(np.int64)] + _POP[((v >> 32) & 0xFFFF).astype(np.int64)] + _POP[((v >> 48) & 0xFFFF).astype(np.int64)]


class _Kind:
    """Nearest-neighbour store for one kind of element (KD-tree for the bulk, brute force for the newest entries)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.bulk = np.zeros((0, dim), np.float32)
        self.recent: list[np.ndarray] = []
        self.hashes: list[int] = []
        self.tree: cKDTree | None = None
        self.chunks: dict[tuple[int, int], list[int]] = defaultdict(list)   # multi-index for "within 4 bits" (5 chunks, pigeonhole)
        self.exact: set[bytes] = set()

    def __len__(self) -> int:
        return len(self.hashes)

    def min_distance(self, vec: np.ndarray) -> float:
        best = np.inf
        if self.tree is not None and len(self.bulk):
            best = float(self.tree.query(vec, k=1)[0])
        if self.recent:
            best = min(best, float(np.min(np.linalg.norm(np.asarray(self.recent) - vec, axis=1))))
        return best

    def near_hash(self, value: int) -> bool:
        for i, chunk in enumerate(self._chunks(value)):
            for index in self.chunks.get((i, chunk), ()):
                if hamming64(self.hashes[index], value) < HAMMING_MIN:
                    return True
        return False

    @staticmethod
    def _chunks(value: int) -> list[int]:
        return [(value >> (13 * i)) & 0x1FFF for i in range(5)]

    def add(self, vec: np.ndarray, value: int, key: bytes) -> None:
        index = len(self.hashes)
        self.hashes.append(value)
        for i, chunk in enumerate(self._chunks(value)):
            self.chunks[(i, chunk)].append(index)
        self.recent.append(vec.astype(np.float32))
        self.exact.add(key)
        if len(self.recent) >= REBUILD_EVERY:
            self.bulk = np.vstack([self.bulk, np.asarray(self.recent, np.float32)]) if len(self.bulk) else np.asarray(self.recent, np.float32)
            self.recent = []
            self.tree = cKDTree(self.bulk)


ROLLING_WINDOW = 300          # videos: small icons and particles only have to differ from the last 300 videos
# How many recent videos each kind must differ from. Short windows on purpose: a window of hundreds of videos used up every
# normal-looking apple, letter and stage, so the novelty search was forced into odd outliers (an apple that no longer reads as
# an apple, harsh stage colours). Recent-only novelty keeps consecutive videos different while every element stays typical;
# the variety between videos comes from combining stage, camera, motion, layout, letter look, music and footage.
ROLLING_WINDOWS = {"shape:": 30, "object:": 12, "letter:": 18, "stage": 45}
ROLLING_PREFIXES = tuple(ROLLING_WINDOWS)


class _Rolling:
    """Same interface as _Kind, but it only remembers the elements of the last ``window`` videos."""

    def __init__(self, dim: int, window: int = ROLLING_WINDOW) -> None:
        self.dim, self.window = dim, window
        self.vecs: list[np.ndarray] = []
        self.hashes: list[int] = []
        self.keys: list[bytes] = []
        self.videos: list[int] = []
        self.exact: set[bytes] = set()
        self._array: np.ndarray | None = None
        self._hash_array: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.hashes)

    def _arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if self._array is None:
            self._array = np.asarray(self.vecs, np.float32).reshape(-1, self.dim)
            self._hash_array = np.asarray(self.hashes, dtype=np.uint64)
        return self._array, self._hash_array

    def min_distance(self, vec: np.ndarray) -> float:
        if not self.vecs:
            return float("inf")
        return float(np.min(np.linalg.norm(self._arrays()[0] - vec, axis=1)))

    def near_hash(self, value: int) -> bool:
        if not self.hashes:
            return False
        return bool(np.any(popcount(self._arrays()[1] ^ np.uint64(value)) < HAMMING_MIN))

    def add(self, vec: np.ndarray, value: int, key: bytes, video: int = 0) -> None:
        self.vecs.append(vec.astype(np.float32))
        self.hashes.append(value)
        self.keys.append(key)
        self.videos.append(video)
        self.exact.add(key)
        self._array = self._hash_array = None

    def evict(self, current_video: int) -> None:
        keep = [i for i, v in enumerate(self.videos) if v > current_video - self.window]
        if len(keep) == len(self.videos):
            return
        self.vecs, self.hashes = [self.vecs[i] for i in keep], [self.hashes[i] for i in keep]
        self.keys, self.videos = [self.keys[i] for i in keep], [self.videos[i] for i in keep]
        self.exact = set(self.keys)
        self._array = self._hash_array = None


@dataclass
class Drawn:
    payload: Any
    vector: np.ndarray
    dhash: int
    draws: int
    relaxations: int
    repeat_fallback: bool
    min_distance: float


@dataclass
class VideoReport:
    """Per-video numbers for the strict-visuals report."""

    generated: int = 0
    draws: int = 0
    retries: int = 0
    relaxations: int = 0
    repeat_fallbacks: int = 0
    stored_pictures: int = 0
    generated_objects: int = 0
    macro_shots: int = 0
    footage_fresh: int = 0
    notes: list[str] = field(default_factory=list)

    def add(self, drawn: Drawn) -> None:
        self.generated += 1
        self.draws += drawn.draws
        self.retries += max(0, drawn.draws - 1)
        self.relaxations += drawn.relaxations
        self.repeat_fallbacks += int(drawn.repeat_fallback)

    def summary(self) -> dict[str, Any]:
        return {k: getattr(self, k) for k in ("generated", "draws", "retries", "relaxations", "repeat_fallbacks", "stored_pictures", "generated_objects", "macro_shots", "footage_fresh")}


class VisualRegistry:
    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else None
        self.kinds: dict[str, _Kind | _Rolling] = {}
        self.video = 0
        self.repeats: dict[str, int] = {}
        self.identity: dict[str, list[int]] = {}   # word -> [builds, failed builds] of the identity check
        self.relaxed: dict[str, int] = {}
        if self.path and self.path.is_file():
            self._load()

    def kind(self, name: str, dim: int):
        if name not in self.kinds:
            window = next((w for prefix, w in ROLLING_WINDOWS.items() if name.startswith(prefix)), None)
            self.kinds[name] = _Rolling(dim, window) if window else _Kind(dim)
        return self.kinds[name]

    def begin_video(self) -> None:
        """Start a new video: icons and particles older than the rolling window stop counting."""
        self.video += 1
        for store in self.kinds.values():
            if isinstance(store, _Rolling):
                store.evict(self.video)

    def _add(self, store, vec, dh, key) -> None:
        if isinstance(store, _Rolling):
            store.add(vec, dh, key, self.video)
        else:
            store.add(vec, dh, key)

    def count(self, name: str) -> int:
        return len(self.kinds[name]) if name in self.kinds else 0

    def draw(self, name: str, make: Callable[[random.Random], tuple[np.ndarray, int, bytes, Any]], rng: random.Random, base_threshold: float,
             *, record: bool = True) -> Drawn:
        """Draw an element of this kind that differs from every earlier one.

        ``make(rng)`` returns (genome vector, thumbnail dHash, exact-genome key, payload)."""
        pool: list[tuple[np.ndarray, int, bytes, Any]] = []
        store = None
        draws = 0
        scored: list[tuple[float, int]] = []
        while draws < MAX_DRAWS:
            vec, dh, key, payload = make(rng)
            draws += 1
            store = self.kind(name, len(vec))
            if key in store.exact or store.near_hash(dh):
                continue                       # hard rules: never an exact genome, never a hash within 4 bits
            distance = store.min_distance(vec)
            if distance >= base_threshold:     # first candidate that clears the full threshold wins
                if record:
                    self._add(store, vec, dh, key)
                return Drawn(payload, vec, dh, draws, 0, False, distance)
            pool.append((vec, dh, key, payload))
            scored.append((distance, len(pool) - 1))
        assert store is not None
        for step, factor in enumerate(RELAX_STEPS[1:], start=1):
            passing = [(d, i) for d, i in scored if d >= base_threshold * factor]
            if passing:
                best_d, best_i = max(passing)
                self.relaxed[name] = self.relaxed.get(name, 0) + 1
                logger.debug("visual_threshold_relaxed kind=%s step=%d factor=%.2f distance=%.3f", name, step, factor, best_d)
                vec, dh, key, payload = pool[best_i]
                if record:
                    self._add(store, vec, dh, key)
                return Drawn(payload, vec, dh, draws, step, False, best_d)
        # Nothing acceptable exists: the last, logged repeat (the caller counts it and may reject the video instead).
        vec, dh, key, payload = make(rng)
        self.repeats[name] = self.repeats.get(name, 0) + 1
        logger.warning("visual_repeat_fallback kind=%s draws=%d", name, draws)
        return Drawn(payload, vec, dh, draws + 1, len(RELAX_STEPS) - 1, True, 0.0)

    # ── persistence: compact float16 vectors + uint64 hashes per kind ─────────────────────
    def save(self) -> None:
        if not self.path:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {"__video__": np.asarray([self.video], dtype=np.int64)}
        for name, store in self.kinds.items():
            if isinstance(store, _Rolling):
                arrays[f"{name}|v"] = np.asarray(store.vecs, np.float32).reshape(-1, store.dim).astype(np.float16)
                arrays[f"{name}|h"] = np.asarray(store.hashes, dtype=np.uint64)
                arrays[f"{name}|t"] = np.asarray(store.videos, dtype=np.int64)
                continue
            vectors = np.vstack([store.bulk] + ([np.asarray(store.recent, np.float32)] if store.recent else [])) if (len(store.bulk) or store.recent) else np.zeros((0, store.dim), np.float32)
            arrays[f"{name}|v"] = vectors.astype(np.float16)
            arrays[f"{name}|h"] = np.asarray(store.hashes, dtype=np.uint64)
        np.savez_compressed(self.path, **arrays)

    def _load(self) -> None:
        with np.load(self.path) as data:
            if "__video__" in data.files:
                self.video = int(data["__video__"][0])
            names = {key.split("|")[0] for key in data.files if "|" in key}
            for name in names:
                vectors, hashes = data[f"{name}|v"].astype(np.float32), data[f"{name}|h"]
                store = self.kind(name, vectors.shape[1])
                times = data[f"{name}|t"] if f"{name}|t" in data.files else np.full(len(hashes), self.video)
                for vec, value, when in zip(vectors, hashes, times):
                    if isinstance(store, _Rolling):
                        store.add(vec, int(value), np.round(vec, 3).tobytes(), int(when))
                    else:
                        store.add(vec, int(value), np.round(vec, 3).tobytes())
                if isinstance(store, _Rolling):
                    store.evict(self.video)
