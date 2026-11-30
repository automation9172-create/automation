"""Procedural icon grammar built from layers. Nothing here reads an image file.

An icon is  base silhouette x surface pattern x outline x inner symbol x palette.  There are 26 base silhouette families; every
layer has its own sampled parameters, and the finished coloured icon is what gets inflated and what the registry hashes, so two
icons of the same family still look different. ``build`` adds fresh micro jitter on every call: the same genome never builds
the same picture twice.
"""
from __future__ import annotations

import colorsys
from dataclasses import dataclass
import math
import random

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .registry import VisualRegistry

FAMILIES = [
    "star", "poly", "blob", "ring", "heart", "arrow", "bell", "check", "burst", "crescent", "drop", "cloud", "leaf", "diamond", "hexagon", "cross", "lightning",
    "clover", "shield", "flag", "gear", "sun", "balloon", "crown", "mountain", "note",
]
PATTERNS = ["solid", "gradient", "stripes", "dots", "checker", "rings", "zigzag", "speckle"]
SYMBOLS = ["none", "dot", "ring", "star", "heart", "cross", "diamond", "triangle", "bar"]
CANVAS = 256
OUT = 128
DIM = len(FAMILIES) + 12 + len(PATTERNS) + 4 + 3 + len(SYMBOLS) + 2 + 14


@dataclass(frozen=True)
class IconGenome:
    family: str
    n: int                 # points / petals / teeth / peaks
    inner: float           # ratio parameter of the silhouette
    round: float
    aspect: float
    skew: float
    tilt: float
    gap: float
    harm: tuple[float, float, float]
    phase: tuple[float, float, float]
    pattern: int
    pscale: float
    pangle: float
    pphase: float
    outline: float         # 0 = none, up to ~0.12 of the size
    symbol: int
    symbol_size: float
    symbol_dy: float
    hue: float
    sat: float
    val: float
    hue2: float
    hue3: float            # outline colour
    hue4: float            # symbol colour

    def vector(self) -> np.ndarray:
        v: list[float] = [1.0 if self.family == f else 0.0 for f in FAMILIES]
        v += [self.n / 12, self.inner, self.round, self.aspect - 1, self.skew, self.tilt / 180, self.gap, *self.harm, math.cos(self.phase[0]) * 0.5]
        v += [1.0 if self.pattern == k else 0.0 for k in range(len(PATTERNS))]
        v += [self.pscale / 8, self.pangle / 180, self.pphase / 6.3, self.outline * 8]
        v += [self.symbol_size, self.symbol_dy, 0.0]
        v += [1.0 if self.symbol == k else 0.0 for k in range(len(SYMBOLS))]
        v += [self.sat, self.val]
        v += [math.cos(6.283 * h) * w for h, w in ((self.hue, 1.0), (self.hue2, 0.7), (self.hue3, 0.5), (self.hue4, 0.5))] + [math.sin(6.283 * h) * w for h, w in ((self.hue, 1.0), (self.hue2, 0.7), (self.hue3, 0.5), (self.hue4, 0.5))]
        v += [0.0] * (DIM - len(v))
        return np.asarray(v[:DIM], np.float32)

    def key(self) -> bytes:
        return np.round(self.vector(), 4).tobytes()


def sample_genome(rng: random.Random, family: str | None = None) -> IconGenome:
    return IconGenome(
        family=family or rng.choice(FAMILIES), n=rng.randint(3, 10), inner=rng.uniform(0.25, 0.7), round=rng.uniform(0.0, 1.0), aspect=rng.uniform(0.75, 1.3), skew=rng.uniform(-0.25, 0.25),
        tilt=rng.uniform(-30, 30), gap=rng.uniform(0.0, 0.6), harm=(rng.uniform(0.05, 0.3), rng.uniform(0.0, 0.2), rng.uniform(0.0, 0.12)), phase=(rng.uniform(0, 6.28), rng.uniform(0, 6.28), rng.uniform(0, 6.28)),
        pattern=rng.randrange(len(PATTERNS)), pscale=rng.uniform(1.5, 7.0), pangle=rng.uniform(0, 180), pphase=rng.uniform(0, 6.28), outline=rng.choice([0.0, rng.uniform(0.02, 0.12)]),
        symbol=rng.randrange(len(SYMBOLS)), symbol_size=rng.uniform(0.18, 0.42), symbol_dy=rng.uniform(-0.2, 0.2), hue=rng.random(), sat=rng.uniform(0.45, 0.95), val=rng.uniform(0.75, 1.0),
        hue2=rng.random(), hue3=rng.random(), hue4=rng.random(),
    )


# ── layer 1: silhouettes (drawn in a unit square, returned as a mask image) ───────────────────────────────
def _polar(radius, count: int = 360) -> np.ndarray:
    a = np.linspace(0, 2 * math.pi, count, endpoint=False)
    r = radius(a)
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def _silhouette(g: IconGenome, rng: random.Random) -> Image.Image:
    img = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(img)
    c, s = CANVAS / 2, CANVAS * 0.46
    n = max(3, g.n)

    def poly(pts, fill=255):
        d.polygon([(c + x * s * g.aspect, c - y * s) for x, y in pts], fill=fill)

    def ell(cx, cy, rx, ry, fill=255):
        d.ellipse((c + (cx - rx) * s * g.aspect, c - (cy + ry) * s, c + (cx + rx) * s * g.aspect, c - (cy - ry) * s), fill=fill)

    f = g.family
    if f in ("star", "burst"):
        k = n + (6 if f == "burst" else 0)
        inner = g.inner * (0.55 if f == "burst" else 1.0)
        poly(_polar(lambda a: inner + (1 - inner) * (0.5 + 0.5 * np.cos(k * a)) ** (1.0 + 2 * g.round)))
    elif f == "poly":
        m = max(3, n - 1)
        poly(_polar(lambda a: np.cos(np.pi / m) / np.cos(((a % (2 * np.pi / m)) - np.pi / m)) * (1 - 0.12 * g.round)))
    elif f == "blob":
        h1, h2, h3 = g.harm
        k = 1 + n % 5
        poly(_polar(lambda a: 0.78 + h1 * np.cos(2 * k * a + g.phase[0]) + h2 * np.cos(3 * k * a + g.phase[1]) + h3 * np.cos((2 * k + 3) * a + g.phase[2])))
    elif f == "ring":
        ell(0, 0, 0.95, 0.95)
        ell(0, 0, g.inner * 0.9, g.inner * 0.9, 0)
        if g.gap > 0.12:
            cut = g.gap * math.pi * 0.8
            poly([(0, 0), (1.2 * math.cos(-cut / 2), 1.2 * math.sin(-cut / 2)), (1.2, 0), (1.2 * math.cos(cut / 2), 1.2 * math.sin(cut / 2))], 0)
    elif f == "heart":
        t = np.linspace(0, 2 * math.pi, 240)
        poly(np.stack([16 * np.sin(t) ** 3 * (1 + 0.15 * g.skew) / 17, (13 * np.cos(t) - 5 * np.cos(2 * t) * (1 + g.round * 0.2) - 2 * np.cos(3 * t) - np.cos(4 * t)) / 17], 1))
    elif f == "arrow":
        shaft, head, w = 0.15 + 0.25 * g.inner, 0.35 + 0.4 * g.gap, 0.55 + 0.35 * g.round
        poly([(-0.95, -shaft), (0.95 - head * 1.2, -shaft), (0.95 - head * 1.2, -w), (0.95, 0.0), (0.95 - head * 1.2, w), (0.95 - head * 1.2, shaft), (-0.95, shaft)])
    elif f == "bell":
        t = np.linspace(0, 1, 60)
        half = 0.28 + 0.62 * np.sin(np.pi * t ** (0.7 + 0.4 * g.round)) ** 0.8 + g.gap * 0.15 * t ** 4
        top = np.stack([half, 0.9 - 1.5 * t], 1)
        poly(np.concatenate([top, top[::-1] * np.array([-1, 1])]))
        ell(0, -0.75, 0.16, 0.16)
    elif f == "check":
        d.line([(c + x * s, c - y * s) for x, y in [(-0.8, 0.05 + g.skew * 0.3), (-0.25, -0.6), (0.85, 0.7 + g.skew * 0.3)]], fill=255, width=int(CANVAS * (0.1 + g.round * 0.1)), joint="curve")
    elif f == "crescent":
        ell(0, 0, 0.92, 0.92)
        ell(0.35 + 0.25 * g.gap, 0.1, 0.8, 0.8, 0)
    elif f == "drop":
        poly([(0, 1.0), (-0.55, -0.1), (0.55, -0.1)])
        ell(0, -0.2, 0.55, 0.55)
    elif f == "cloud":
        for cx, cy, r in [(-0.45, -0.1, 0.38), (0.0, 0.2, 0.48), (0.45, -0.05, 0.4), (0.2, -0.2, 0.36 + 0.1 * g.round), (-0.15, -0.15, 0.36)]:
            ell(cx, cy, r, r)
        d.rectangle((c - 0.85 * s * g.aspect, c + 0.1 * s, c + 0.85 * s * g.aspect, c + 0.38 * s), fill=255)
    elif f == "leaf":
        y = np.linspace(-1, 1, 40)
        w = 0.62 * (1 - y ** 2) ** (0.7 + 0.4 * g.round) * (1 + 0.2 * y * g.skew)
        poly(np.concatenate([np.stack([w, y], 1), np.stack([-w, y], 1)[::-1]]))
    elif f == "diamond":
        poly([(0, 1), (0.62 + 0.2 * g.round, 0), (0, -1), (-0.62 - 0.2 * g.round, 0)])
    elif f == "hexagon":
        poly([(math.cos(math.pi / 3 * k), math.sin(math.pi / 3 * k)) for k in range(6)])
    elif f == "cross":
        w = 0.25 + 0.25 * g.inner
        poly([(-w, 1), (w, 1), (w, w), (1, w), (1, -w), (w, -w), (w, -1), (-w, -1), (-w, -w), (-1, -w), (-1, w), (-w, w)])
    elif f == "lightning":
        poly([(0.2, 1.0), (-0.55, -0.1), (-0.05, -0.1), (-0.25, -1.0), (0.6, 0.15), (0.05, 0.15)])
    elif f == "clover":
        for k in range(3 + (n % 2)):
            a = 2 * math.pi * k / (3 + (n % 2)) + math.pi / 2
            ell(0.45 * math.cos(a), 0.45 * math.sin(a), 0.42, 0.42)
        poly([(-0.06, -0.2), (0.06, -0.2), (0.12, -1.0), (0.0, -1.0)])
    elif f == "shield":
        poly([(-0.8, 0.85), (0.8, 0.85), (0.8, 0.0), (0.45, -0.6), (0.0, -1.0), (-0.45, -0.6), (-0.8, 0.0)])
    elif f == "flag":
        poly([(-0.85, -1), (-0.72, -1), (-0.72, 1), (-0.85, 1)])
        poly([(-0.72, 0.95), (0.9, 0.55 + 0.2 * g.skew), (-0.72, 0.1)])
    elif f == "gear":
        teeth = 6 + n
        poly(_polar(lambda a: 0.78 + 0.2 * (np.sin(teeth * a) > 0.1)))
        ell(0, 0, g.inner * 0.4, g.inner * 0.4, 0)
    elif f == "sun":
        ell(0, 0, 0.55, 0.55)
        for k in range(6 + n):
            a = 2 * math.pi * k / (6 + n)
            poly([(0.7 * math.cos(a - 0.12), 0.7 * math.sin(a - 0.12)), (1.0 * math.cos(a), 1.0 * math.sin(a)), (0.7 * math.cos(a + 0.12), 0.7 * math.sin(a + 0.12))])
    elif f == "balloon":
        ell(0, 0.2, 0.62, 0.78)
        poly([(0, -0.55), (-0.1, -0.72), (0.1, -0.72)])
    elif f == "crown":
        peaks = 3 + n % 3
        pts = [(-0.9, -0.6), (-0.9, 0.2)]
        for k in range(peaks):
            x = -0.9 + 1.8 * (k + 0.5) / peaks
            pts += [(x - 0.9 / peaks * 0.5, 0.2), (x, 0.9), (x + 0.9 / peaks * 0.5, 0.2)]
        poly(pts + [(0.9, 0.2), (0.9, -0.6)])
    elif f == "mountain":
        poly([(-1, -0.7), (-0.35, 0.6), (0.1, -0.7)])
        poly([(-0.2, -0.7), (0.45, 0.9), (1.0, -0.7)])
    else:   # note
        ell(-0.3, -0.55, 0.32, 0.24)
        poly([(-0.02, -0.55), (0.1, -0.55), (0.1, 0.9), (-0.02, 0.9)])
        poly([(0.1, 0.9), (0.6, 0.55 + 0.2 * g.skew), (0.1, 0.35)])
    return img


# ── layers 2-5: pattern, outline, inner symbol, palette ──────────────────────────────────────────────────
def _rgb(h: float, s: float, v: float) -> np.ndarray:
    return np.asarray(colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v))), np.float32)


def pattern_layer(pid: int, size: int, pscale: float, pangle: float, pphase: float) -> np.ndarray:
    """A 0..1 surface pattern (stripes, dots, checker, rings, zigzag, speckle, gradient) over a size x size square."""
    yy, xx = np.mgrid[0:size, 0:size] / size
    a = math.radians(pangle)
    u = xx * math.cos(a) + yy * math.sin(a)
    k = pscale
    name = PATTERNS[pid]
    if name == "gradient":
        return np.clip(u * 1.2 - 0.1 + 0.1 * math.sin(pphase), 0, 1)
    if name == "stripes":
        return (np.floor(u * k * 2 + pphase) % 2).astype(np.float32)
    if name == "dots":
        return (np.hypot((xx * k * 3) % 1.0 - 0.5, (yy * k * 3) % 1.0 - 0.5) < 0.28).astype(np.float32)
    if name == "checker":
        return ((np.floor(xx * k * 2) + np.floor(yy * k * 2)) % 2).astype(np.float32)
    if name == "rings":
        return (np.floor(np.hypot(xx - 0.5, yy - 0.5) * k * 4 + pphase) % 2).astype(np.float32)
    if name == "zigzag":
        return ((np.floor((yy + 0.08 * np.abs(((xx * k * 4) % 2) - 1)) * k * 2 + pphase)) % 2).astype(np.float32)
    if name == "speckle":
        rng = np.random.default_rng(int(pphase * 1000))
        return (ndimage.gaussian_filter(rng.random((size, size)), 1.2) > 0.52).astype(np.float32)
    return np.zeros((size, size), np.float32)


def _pattern(g: IconGenome, size: int) -> np.ndarray:
    return pattern_layer(g.pattern, size, g.pscale, g.pangle, g.pphase)


def _symbol(g: IconGenome, size: int) -> np.ndarray:
    img = Image.new("L", (size, size), 0)
    d = ImageDraw.Draw(img)
    c, r = size / 2, size * g.symbol_size / 2
    cy = c - g.symbol_dy * size * 0.5
    name = SYMBOLS[g.symbol]
    if name == "dot":
        d.ellipse((c - r, cy - r, c + r, cy + r), fill=255)
    elif name == "ring":
        d.ellipse((c - r, cy - r, c + r, cy + r), fill=255)
        d.ellipse((c - r * 0.55, cy - r * 0.55, c + r * 0.55, cy + r * 0.55), fill=0)
    elif name == "star":
        pts = [(c + (r if k % 2 == 0 else r * 0.45) * math.sin(k * math.pi / 5), cy - (r if k % 2 == 0 else r * 0.45) * math.cos(k * math.pi / 5)) for k in range(10)]
        d.polygon(pts, fill=255)
    elif name == "heart":
        t = np.linspace(0, 2 * math.pi, 80)
        d.polygon([(c + 16 * math.sin(a) ** 3 * r / 17, cy - (13 * math.cos(a) - 5 * math.cos(2 * a) - 2 * math.cos(3 * a) - math.cos(4 * a)) * r / 17) for a in t], fill=255)
    elif name == "cross":
        w = r * 0.32
        d.rectangle((c - r, cy - w, c + r, cy + w), fill=255)
        d.rectangle((c - w, cy - r, c + w, cy + r), fill=255)
    elif name == "diamond":
        d.polygon([(c, cy - r), (c + r * 0.7, cy), (c, cy + r), (c - r * 0.7, cy)], fill=255)
    elif name == "triangle":
        d.polygon([(c, cy - r), (c + r, cy + r * 0.8), (c - r, cy + r * 0.8)], fill=255)
    elif name == "bar":
        d.rectangle((c - r, cy - r * 0.25, c + r, cy + r * 0.25), fill=255)
    return np.asarray(img, np.float32) / 255.0


def build(g: IconGenome, rng: random.Random, size: int = OUT) -> np.ndarray:
    """The finished coloured icon as an RGBA picture. Fresh micro jitter every call: the same genome never repeats exactly."""
    mask_img = _silhouette(g, rng)
    angle = g.tilt + rng.uniform(-4, 4)
    mask_img = mask_img.rotate(angle, resample=Image.BICUBIC, expand=False).resize((size, size), Image.LANCZOS)
    jitter = ndimage.gaussian_filter(np.random.default_rng(rng.randrange(1 << 30)).standard_normal((size, size)), 6) * 0.5
    mask = np.asarray(mask_img, np.float32) / 255.0
    mask = np.clip(ndimage.gaussian_filter(mask, 0.6) + 0.02 * jitter, 0, 1)
    solid = mask > 0.5
    base, col2, col3, col4 = _rgb(g.hue, g.sat, g.val), _rgb(g.hue2, 0.85, 1.0), _rgb(g.hue3, 0.9, 0.35), _rgb(g.hue4, 0.7, 1.0)
    pat = _pattern(g, size)[..., None]
    rgb = base * (1 - pat) + col2 * pat if PATTERNS[g.pattern] != "gradient" else base * (1 - pat) + col2 * pat
    if g.outline > 0.005:
        inside = ndimage.binary_erosion(solid, iterations=max(1, int(g.outline * size)))
        rgb = np.where(solid[..., None] & ~inside[..., None], col3, rgb)
    if g.symbol:
        sym = _symbol(g, size) * ndimage.gaussian_filter(solid.astype(np.float32), 1.0)
        rgb = rgb * (1 - sym[..., None]) + col4 * sym[..., None]
    out = np.zeros((size, size, 4), np.uint8)
    out[..., :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = (mask * 255).astype(np.uint8)
    return out


def dhash_gray(gray: np.ndarray) -> int:
    """64-bit difference hash of a 2-D grayscale image (any size)."""
    small = Image.fromarray(np.clip(gray, 0, 255).astype(np.uint8)).resize((9, 8), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.int16)
    value = 0
    for bit in (arr[:, 1:] > arr[:, :-1]).flatten():
        value = (value << 1) | int(bit)
    return value


def dhash_of(rgba: np.ndarray, genome: IconGenome | None = None) -> int:
    """Hash of the finished icon's thumbnail (luminance of the coloured picture where it is opaque)."""
    rgb = rgba[..., :3].astype(np.float32)
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return dhash_gray(luma * (rgba[..., 3] > 127) + 40.0 * (rgba[..., 3] > 127))


def draw_shape(registry: VisualRegistry, rng: random.Random, family: str | None = None, threshold: float = 0.25):
    """An icon that differs from the icons of the last 300 videos. Returns (Drawn, rgba picture, genome)."""
    def make(r: random.Random):
        genome = sample_genome(r, family)
        picture = build(genome, r, 64)
        return genome.vector(), dhash_of(picture), genome.key(), genome

    drawn = registry.draw(f"shape:{family or 'any'}", make, rng, threshold)
    genome = drawn.payload
    return drawn, build(genome, rng, OUT), genome


def material_for(genome: IconGenome):
    """Icons carry their colours in the picture; the material only adds a little gloss."""
    from ..g3d.material import Material

    return Material(spec=0.55, rim=0.25)
