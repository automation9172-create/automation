"""Procedural shape grammar for icons, marks and particles. Nothing here reads an image file.

A ``ShapeGenome`` is a family plus sampled numbers. ``build(genome, rng)`` draws the silhouette at runtime and applies fresh
micro jitter, so two builds of the same genome are never identical. The silhouette is then inflated into a 3D toy by the
normal inflate step (it inflates a drawn mask, not a stored drawing).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random

import numpy as np
from PIL import Image, ImageDraw

from .registry import VisualRegistry

FAMILIES = ["star", "poly", "blob", "ring", "heart", "arrow", "bell", "check", "burst"]
PATTERNS = ["solid", "gradient", "stripes", "dots"]
DIM = len(FAMILIES) + 15 + 11
CANVAS = 256   # supersampled drawing size; the result is 128 px


@dataclass(frozen=True)
class ShapeGenome:
    family: str
    points: int
    inner: float       # star inner radius ratio / ring hole ratio / arrow shaft width
    round: float       # corner rounding 0..1
    sym: int           # rotational symmetry for blobs
    harm: tuple[float, float, float]
    phase: tuple[float, float, float]
    aspect: float      # x/y stretch
    skew: float
    tilt: float        # degrees
    gap: float         # ring opening / arrow head length / bell flare
    thick: float       # stroke thickness for check marks and rings
    pattern: int = 0   # surface style: index into PATTERNS
    pscale: float = 3.0
    pphase: float = 0.0
    hue: float = 0.0
    sat: float = 0.7
    val: float = 0.95
    hue2: float = 0.5

    def vector(self) -> np.ndarray:
        one = [1.0 if self.family == f else 0.0 for f in FAMILIES]
        return np.asarray(one + [self.points / 12, self.inner, self.round, self.sym / 6, *self.harm, *(p / 6.3 for p in self.phase),
                                 self.aspect - 1, self.skew, self.tilt / 180, self.gap, self.thick,
                                 *(1.0 if self.pattern == k else 0.0 for k in range(4)), self.pscale / 6, self.pphase / 6.3,
                                 math.cos(6.283 * self.hue), math.sin(6.283 * self.hue), self.sat, self.val, math.cos(6.283 * self.hue2) * 0.5], np.float32)

    def key(self) -> bytes:
        return np.round(self.vector(), 4).tobytes()


def sample_genome(rng: random.Random, family: str | None = None) -> ShapeGenome:
    family = family or rng.choice(FAMILIES)
    return ShapeGenome(
        family=family, points=rng.randint(4, 10), inner=rng.uniform(0.25, 0.7), round=rng.uniform(0.0, 1.0), sym=rng.randint(1, 6),
        harm=(rng.uniform(0.05, 0.3), rng.uniform(0.0, 0.2), rng.uniform(0.0, 0.12)), phase=(rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)),
        aspect=rng.uniform(0.75, 1.3), skew=rng.uniform(-0.25, 0.25), tilt=rng.uniform(-30, 30), gap=rng.uniform(0.0, 0.6), thick=rng.uniform(0.12, 0.3),
        pattern=rng.randrange(4), pscale=rng.uniform(1.5, 6.0), pphase=rng.uniform(0, 6.28), hue=rng.random(), sat=rng.uniform(0.45, 0.95),
        val=rng.uniform(0.8, 1.0), hue2=rng.random(),
    )


def _polar(radius, count: int = 360) -> np.ndarray:
    angles = np.linspace(0, 2 * math.pi, count, endpoint=False)
    r = radius(angles)
    return np.stack([r * np.cos(angles), r * np.sin(angles)], 1)


def _outline(g: ShapeGenome, rng: random.Random) -> list[np.ndarray]:
    """One or more polygons in the unit square (-1..1), before jitter."""
    if g.family == "star" or g.family == "burst":
        n = g.points + (6 if g.family == "burst" else 0)
        inner = g.inner * (0.6 if g.family == "burst" else 1.0)
        shape = lambda a: 1.0 * (inner + (1 - inner) * (0.5 + 0.5 * np.cos(n * a)) ** (1.0 + 2 * g.round))  # noqa: E731
        return [_polar(shape)]
    if g.family == "poly":
        n = max(3, g.points - 1)
        corners = 1.0 / (np.cos(np.pi / n) * (1 - 0.35 * g.round) + 0.35 * g.round)
        shape = lambda a: corners * np.cos(np.pi / n) / np.cos(((a % (2 * np.pi / n)) - np.pi / n)) * (1 - 0.0)  # noqa: E731
        return [_polar(lambda a: np.clip(shape(a), 0.4, 1.2) * (1 - 0.12 * g.round * (0.5 + 0.5 * np.cos(n * a))))]
    if g.family == "blob":
        h1, h2, h3 = g.harm
        s = g.sym
        return [_polar(lambda a: 0.78 + h1 * np.cos(2 * s * a + g.phase[0]) + h2 * np.cos(3 * s * a + g.phase[1]) + h3 * np.cos((2 * s + 3) * a + g.phase[2]))]
    if g.family == "ring":
        outer = _polar(lambda a: 0.95 + 0.05 * g.harm[0] * np.cos(3 * a + g.phase[0]))
        hole = _polar(lambda a: g.inner * 0.9 + 0.04 * np.cos(2 * a + g.phase[1]))
        cut = g.gap * math.pi * 0.8
        if g.gap > 0.12:   # an open ring (like a "C"): remove a wedge by drawing it as a background-coloured polygon later
            return [outer, hole, np.array([[0, 0], [1.2 * math.cos(-cut / 2), 1.2 * math.sin(-cut / 2)], [1.2, 0], [1.2 * math.cos(cut / 2), 1.2 * math.sin(cut / 2)]])]
        return [outer, hole]
    if g.family == "heart":
        t = np.linspace(0, 2 * math.pi, 240)
        x = 16 * np.sin(t) ** 3 * (1 + 0.15 * g.skew)
        y = 13 * np.cos(t) - 5 * np.cos(2 * t) * (1 + g.round * 0.2) - 2 * np.cos(3 * t) - np.cos(4 * t)
        return [np.stack([x / 17, y / 17], 1)]
    if g.family == "arrow":
        shaft, head = 0.15 + 0.25 * g.inner, 0.35 + 0.4 * g.gap
        w = 0.55 + 0.35 * g.round
        return [np.array([[-0.95, -shaft], [0.95 - head * 1.2, -shaft], [0.95 - head * 1.2, -w], [0.95, 0.0], [0.95 - head * 1.2, w], [0.95 - head * 1.2, shaft], [-0.95, shaft]])]
    if g.family == "bell":
        t = np.linspace(0, 1, 60)
        half = 0.28 + 0.62 * np.sin(np.pi * t ** (0.7 + 0.4 * g.round)) ** (0.8) + g.gap * 0.15 * t ** 4
        top = np.stack([half, 0.9 - 1.5 * t], 1)
        poly = np.concatenate([top, top[::-1] * np.array([-1, 1])])
        clapper = _polar(lambda a: 0.16 + 0.0 * a) + np.array([0.0, -0.75])
        return [poly, clapper]
    # check mark: a thick stroke along three points
    p0, p1, p2 = np.array([-0.8, 0.05 + g.skew * 0.3]), np.array([-0.25, -0.6]), np.array([0.85, 0.7 + g.skew * 0.3])
    return [np.stack([p0, p1, p2], 1).T.reshape(-1, 2), np.array([g.thick])]  # stroke polyline + width


def build(g: ShapeGenome, rng: random.Random, size: int = 128) -> np.ndarray:
    """RGBA picture (white shape on transparent) drawn at runtime with fresh micro jitter for this instance."""
    image = Image.new("L", (CANVAS, CANVAS), 0)
    draw = ImageDraw.Draw(image)
    jitter = lambda pts: pts * (1 + np.array([rng.uniform(-0.015, 0.015) for _ in range(len(pts))])[:, None])  # noqa: E731
    angle = math.radians(g.tilt + rng.uniform(-4, 4))
    rotate = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    scale = CANVAS * 0.46

    def to_px(pts: np.ndarray) -> list[tuple[float, float]]:
        pts = np.asarray(pts) * np.array([g.aspect, 1.0]) * (1 + rng.uniform(-0.02, 0.02))
        pts = pts @ rotate.T
        return [(CANVAS / 2 + x * scale, CANVAS / 2 - y * scale) for x, y in pts]

    parts = _outline(g, rng)
    if g.family == "check":
        draw.line(to_px(jitter(parts[0])), fill=255, width=int(CANVAS * parts[1][0] * 0.55), joint="curve")
    elif g.family == "ring":
        draw.polygon(to_px(jitter(parts[0])), fill=255)
        draw.polygon(to_px(parts[1]), fill=0)
        if len(parts) > 2:
            draw.polygon(to_px(parts[2]), fill=0)
    elif g.family == "bell":
        draw.polygon(to_px(jitter(parts[0])), fill=255)
        draw.polygon(to_px(parts[1]), fill=255)
    else:
        draw.polygon(to_px(jitter(parts[0])), fill=255)
    mask = np.asarray(image.resize((size, size), Image.LANCZOS))
    rgba = np.zeros((size, size, 4), np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = mask
    return rgba


def dhash_gray(gray: np.ndarray) -> int:
    """64-bit difference hash of a 2-D grayscale image (any size)."""
    small = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).resize((9, 8), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    value = 0
    for bit in (arr[:, 1:] > arr[:, :-1]).flatten():
        value = (value << 1) | int(bit)
    return value


def styled_gray(rgba: np.ndarray, g: ShapeGenome) -> np.ndarray:
    """What the finished icon looks like in luminance: the silhouette shaded by its surface style."""
    h, w = rgba.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    if PATTERNS[g.pattern] == "gradient":
        wave = 0.5 + 0.5 * np.sin(g.pphase) * (yy - 0.5) * 2 + 0.3 * (xx - 0.5)
    elif PATTERNS[g.pattern] == "stripes":
        wave = (np.floor(yy * g.pscale * 2 + g.pphase) % 2)
    elif PATTERNS[g.pattern] == "dots":
        wave = ((np.floor(xx * g.pscale * 3 + g.pphase) + np.floor(yy * g.pscale * 3)) % 2) * 0.8
    else:
        wave = np.zeros_like(xx)
    base = 0.299 * g.val + 0.2 * g.sat
    colour2 = 0.5 + 0.4 * math.cos(6.283 * g.hue2)
    gray = 255 * (0.25 + 0.5 * base + 0.35 * wave * (colour2 - base))
    return gray * (rgba[..., 3] > 127)


def dhash_of(rgba: np.ndarray, g: ShapeGenome | None = None) -> int:
    """Hash of the thumbnail: the silhouette alone, or the silhouette plus its surface style when a genome is given."""
    return dhash_gray(styled_gray(rgba, g) if g is not None else rgba[..., 3])


def material_for(g: ShapeGenome):
    """The renderer material that matches this genome's surface style."""
    import colorsys

    from ..g3d.material import Material

    tint = colorsys.hsv_to_rgb(g.hue, g.sat, g.val)
    col2 = colorsys.hsv_to_rgb(g.hue2, 0.6, 1.0)
    return Material(tint=tint, col2=col2, pattern=PATTERNS[g.pattern], pscale=g.pscale, pphase=g.pphase, spec=0.6, rim=0.3)


def draw_shape(registry: VisualRegistry, rng: random.Random, family: str | None = None, threshold: float = 0.25):
    """A shape that differs from every earlier shape of its family. Returns (Drawn, rgba picture, genome)."""
    def make(r: random.Random):
        genome = sample_genome(r, family)
        picture = build(genome, r, 64)
        return genome.vector(), dhash_of(picture, genome), genome.key(), genome

    drawn = registry.draw(f"shape:{family or 'any'}", make, rng, threshold)
    genome = drawn.payload
    return drawn, build(genome, rng, 128), genome
