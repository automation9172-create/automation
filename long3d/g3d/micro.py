"""Micro-animations for the long-lesson 3D scenes: entrances, speech reactions, sparkle bursts, camera nudges and exits.

Everything is a pure function of time and a per-scene seed, so each scene of each video gets its own combination while the
motion stays readable for small children (short, springy, never jerky).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

ENTRANCES = ("pop", "drop", "spin", "rise", "swing")
EXIT_SECONDS = 0.32


def _ease_out_back(x: float, overshoot: float = 1.7) -> float:
    x = min(max(x, 0.0), 1.0) - 1.0
    return 1.0 + (overshoot + 1.0) * x ** 3 + overshoot * x ** 2


def _ease_in_out(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


@dataclass(frozen=True)
class Entrance:
    """Scale, vertical offset and spin (degrees) of a letter ``u`` seconds after it appears."""

    kind: str
    seconds: float = 0.55

    def at(self, u: float) -> tuple[float, float, float]:
        if u <= 0:
            return 0.0, 0.0, 0.0
        k = min(1.0, u / self.seconds)
        if self.kind == "drop":
            return min(1.0, k * 3), 2.6 * (1 - _ease_out_back(k, 1.2)), 0.0
        if self.kind == "spin":
            return _ease_out_back(k), 0.0, 360.0 * (1 - _ease_in_out(k))
        if self.kind == "rise":
            return _ease_out_back(k, 1.2), -1.4 * (1 - _ease_out_back(k, 1.0)), 0.0
        if self.kind == "swing":
            return _ease_out_back(k), 0.0, 35.0 * math.exp(-4 * u) * math.cos(9 * u)
        return _ease_out_back(k, 2.2), 0.0, 0.0   # pop


def speech_boing(t: float, start: float, length: float) -> tuple[float, float]:
    """(squash_x, squash_y) for a word being spoken: a quick boing on the first syllable, then a soft wobble."""
    u = t - start
    if u < 0 or u > length + 0.4:
        return 1.0, 1.0
    hit = math.exp(-u * 7.0) * math.cos(u * 22.0) * 0.16
    wobble = 0.025 * math.sin(u * 14.0) * (1.0 if u < length else math.exp(-(u - length) * 8))
    return 1.0 - hit * 0.6 + wobble, 1.0 + hit - wobble


def exit_scale(t: float, duration: float) -> float:
    """1 during the scene, easing to a small pop-out in the last EXIT_SECONDS (the scene fade then hides it)."""
    left = duration - t
    if left >= EXIT_SECONDS:
        return 1.0
    k = 1.0 - max(left, 0.0) / EXIT_SECONDS
    return max(0.05, 1.0 + 0.12 * math.sin(k * math.pi) - _ease_in_out(k) ** 2 * 0.9)


def camera_nudge(t: float, moment: float, amount: float) -> float:
    """Distance change (negative = closer) that eases in around ``moment`` and back out."""
    u = t - moment
    if u < -0.6 or u > 2.6:
        return 0.0
    if u < 0.3:
        return -amount * _ease_in_out((u + 0.6) / 0.9)
    return -amount * (1 - _ease_in_out((u - 0.3) / 2.3))


@dataclass(frozen=True)
class Burst:
    """Small decorations that fly out of the object when its word is spoken and shrink away."""

    count: int
    spread: float
    lift: float
    spin: float
    phase: float

    def particles(self, t: float, start: float) -> list[tuple[float, float, float, float, float]]:
        """[(dx, dy, dz, size, spin_deg)] relative to the object centre; empty outside the burst."""
        u = t - start
        if u < 0 or u > 1.1:
            return []
        out = []
        reach = _ease_out_back(min(1.0, u / 0.5), 1.0) * self.spread
        size = 0.22 * math.sin(min(1.0, u / 1.1) * math.pi)
        for i in range(self.count):
            a = self.phase + 2 * math.pi * i / self.count
            out.append((reach * math.cos(a), reach * math.sin(a) * 0.8 + self.lift * u, 0.4, size, self.spin * u + i * 40))
        return out


@dataclass(frozen=True)
class SceneMotion:
    upper: Entrance
    lower: Entrance
    burst: Burst
    camera_push: float
    caption_wave: bool


def sample_scene_motion(seed: int) -> SceneMotion:
    r = random.Random(seed * 7919 + 17)
    upper, lower = r.sample(ENTRANCES, 2)
    burst = Burst(count=r.randint(5, 8), spread=r.uniform(1.1, 1.6), lift=r.uniform(0.2, 0.8), spin=r.uniform(120, 360), phase=r.uniform(0, math.tau))
    return SceneMotion(Entrance(upper, r.uniform(0.45, 0.65)), Entrance(lower, r.uniform(0.45, 0.65)), burst, r.uniform(0.25, 0.6), r.random() < 0.5)
