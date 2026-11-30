"""Registered looks for the big visual elements: letters, the stage (sky, background layers, floor, lights) and nothing else.

Letters and stages are checked against *all* earlier ones, not a rolling window. Each has a genome vector and a 64-bit dHash of its
thumbnail (a numpy render of the letter's shading, or of the stage's sky, background layers and floor).
"""
from __future__ import annotations

import colorsys
import math
from functools import lru_cache
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from ..g3d.inflate import InflateParams
from ..g3d.stage import AMBIENT_KINDS, FLOORS, SCHEMES, StageGenome, sample_stage
from .registry import VisualRegistry
from .shapes import PATTERNS, dhash_gray, pattern_layer

FONT_CANDIDATES = [
    r"C:\Windows\Fonts\comicbd.ttf", r"C:\Windows\Fonts\ARLRDBD.TTF", r"C:\Windows\Fonts\trebucbd.ttf", r"C:\Windows\Fonts\impact.ttf", r"C:\Windows\Fonts\calibrib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansCondensed-Bold.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf", "/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationMono-Bold.ttf",
]


def project_fonts(root: Path | str | None) -> list[Path]:
    """Every .ttf/.otf the owner placed in <root>/fonts (OFL fonts), sorted by name."""
    folder = Path(root) / "fonts" if root else None
    if not folder or not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in (".ttf", ".otf") and p.is_file())


def available_fonts(extra: list[Path] | None = None, root: Path | str | None = None) -> list[Path]:
    paths = project_fonts(root) + [Path(p) for p in (extra or [])] + [Path(p) for p in FONT_CANDIDATES]
    seen: list[Path] = []
    for path in paths:
        if path.is_file() and path not in seen:
            seen.append(path)
    return seen


# ── letters ──────────────────────────────────────────────────────────────────────────────────
def _letter_mask(char: str, font: Path, size: int = 64) -> np.ndarray:
    image = Image.new("L", (size * 2, size * 2), 0)
    ImageDraw.Draw(image).text((size, size), char, font=ImageFont.truetype(str(font), size), fill=255, anchor="mm")
    arr = np.asarray(image)
    ys, xs = np.nonzero(arr > 127)
    if len(ys) == 0:
        return np.zeros((size, size), bool)
    crop = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).resize((size, size), Image.LANCZOS)
    return np.asarray(crop) > 127


@lru_cache(maxsize=2048)
def _small_mask(char: str, font_path: str, size: int) -> np.ndarray:
    """The letter cropped to its bounding box and fitted to a size x size square (cached per letter and font)."""
    canvas = Image.new("L", (size * 4, size * 4), 0)
    ImageDraw.Draw(canvas).text((size * 2, size * 2), char, font=ImageFont.truetype(font_path, size * 2), fill=255, anchor="mm")
    arr = np.asarray(canvas)
    ys, xs = np.nonzero(arr > 127)
    if len(ys) == 0:
        return np.zeros((size, size), np.float32)
    crop = Image.fromarray(arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]).resize((size, size), Image.LANCZOS)
    return np.asarray(crop, np.float32) / 255.0


def letter_rgba(char: str, font: Path, look: dict, size: int = 600) -> np.ndarray:
    """The coloured letter picture that gets inflated: base colour x pattern x outline colour (legibility is kept: the pattern colour stays close)."""
    if size <= 128:   # thumbnail path: cached crop, no font work
        mask = _small_mask(char, str(font), size)
    else:
        canvas = Image.new("L", (size * 2, size * 2), 0)
        ImageDraw.Draw(canvas).text((size, size), char, font=ImageFont.truetype(str(font), size), fill=255, anchor="mm")
        mask = np.asarray(canvas, np.float32) / 255.0
    base = np.asarray(colorsys.hsv_to_rgb(look["hue"], look["sat"], look["val"]), np.float32)
    col2 = np.asarray(colorsys.hsv_to_rgb((look["hue"] + look["dhue"]) % 1.0, min(1.0, look["sat"] * 0.9), min(1.0, look["val"] * look["dval"])), np.float32)
    col3 = np.asarray(colorsys.hsv_to_rgb(look["hue3"], 0.8, 0.3), np.float32)
    n = mask.shape[0]
    pat = pattern_layer(look["pattern"], n, look["pscale"], look["pangle"], look["pphase"])[..., None] * look["pamount"]
    rgb = base * (1 - pat) + col2 * pat
    if look["outline"] > 0.01:
        inside = ndimage.binary_erosion(mask > 0.5, iterations=max(1, int(look["outline"] * n * 0.04)))
        rgb = np.where(((mask > 0.5) & ~inside)[..., None], col3, rgb)
    out = np.zeros((n, n, 4), np.uint8)
    out[..., :3] = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
    out[..., 3] = (mask * 255).astype(np.uint8)
    return out


def letter_thumbnail(char: str, font: Path, p: dict, size: int = 64) -> np.ndarray:
    """Luminance of the finished 3D letter: its coloured layers, bevelled rim shading, gradient and eyes."""
    small = letter_rgba(char, font, p, size).astype(np.float32)
    mask = small[..., 3] > 127
    luma = (0.299 * small[..., 0] + 0.587 * small[..., 1] + 0.114 * small[..., 2]) / 255.0
    edt = ndimage.distance_transform_edt(mask)
    edge = np.clip(edt / max(float(edt.max()) * p["rim"], 1e-6), 0, 1)
    lum = luma * (0.5 + 0.5 * np.sqrt(1 - (1 - edge) ** 2)) * (1 + p["dome"] * edt / max(float(edt.max()), 1e-6))
    lum = lum * (1 - p["gradient"] * np.linspace(0, 1, size)[:, None])
    if p["eyes"]:
        rows, cols = np.nonzero(mask[: size // 3])
        if len(rows):
            cx, cy = int(np.median(cols)), int(rows.min()) + 4
            for dx in (-5, 5):
                lum[max(cy - 2, 0):cy + 3, max(cx + dx - 2, 0):cx + dx + 3] = 1.0
                lum[max(cy - 1, 0):cy + 2, max(cx + dx - 1, 0):cx + dx + 2] = 0.0
    return 255 * np.clip(lum, 0, 1) * mask


def draw_letter(registry: VisualRegistry, rng: random.Random, char: str, fonts: list[Path], threshold: float = 0.2):
    """A letter look unlike every earlier look of this letter. Returns (Drawn, look)."""
    kind = f"letter:{char}"

    def make(r: random.Random):
        look = dict(font=r.randrange(len(fonts)), hue=r.random(), sat=r.uniform(0.55, 0.95), val=r.uniform(0.75, 1.0), thickness=r.uniform(0.10, 0.30), rim=r.uniform(0.35, 0.9), dome=r.uniform(0.0, 0.6),
                    back=r.uniform(0.55, 1.0), outline=r.choice([0.0, r.uniform(0.1, 0.45)]), gradient=r.uniform(0.0, 0.3), noise=r.uniform(0.0, 0.012), eyes=r.random() < 0.5,
                    pattern=r.randrange(len(PATTERNS)), pscale=r.uniform(1.5, 6.0), pangle=r.uniform(0, 180), pphase=r.uniform(0, 6.28), pamount=r.uniform(0.35, 0.8),
                    dhue=r.uniform(-0.15, 0.15), dval=r.uniform(0.55, 0.9), hue3=r.random())
        vec = np.array([look["font"] / max(len(fonts) - 1, 1), math.cos(6.283 * look["hue"]), math.sin(6.283 * look["hue"]), look["sat"], look["val"], look["thickness"] * 3, look["rim"], look["dome"],
                        look["back"], look["outline"] * 2, look["gradient"] * 3, look["noise"] * 40, float(look["eyes"]),
                        *(1.0 if look["pattern"] == k else 0.0 for k in range(len(PATTERNS))), look["pscale"] / 6, look["pangle"] / 180, look["pphase"] / 6.3, look["pamount"],
                        look["dhue"] * 3, look["dval"], math.cos(6.283 * look["hue3"]) * 0.5], np.float32)
        return vec, dhash_gray(letter_thumbnail(char, fonts[look["font"]], look)), np.round(vec, 4).tobytes(), look

    drawn = registry.draw(kind, make, rng, threshold)
    return drawn, drawn.payload


def look_params(look: dict, seed: int) -> InflateParams:
    return InflateParams(look["thickness"], look["rim"], look["dome"], look["back"], look["outline"], 0.0, look["gradient"], look["noise"], 6.0, False, "solid")


def look_colour(look: dict) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb(look["hue"], look["sat"], look["val"])
    return int(r * 255), int(g * 255), int(b * 255)


# ── stage and background ─────────────────────────────────────────────────────────────────────
def stage_vector(s: StageGenome) -> np.ndarray:
    v: list[float] = []
    for colour in (s.top, s.mid, s.bot, s.floor, s.floor2):
        v += list(colour)
    v += [1.0 if s.scheme == k else 0.0 for k in SCHEMES] + [1.0 if s.floor_kind == k else 0.0 for k in FLOORS] + [1.0 if s.ambient_kind == k else 0.0 for k in AMBIENT_KINDS]
    for kind, col, (a, b, speed, w) in s.layers:
        v += [kind / 5, *col, a / 4, b, speed, w]
    v += [s.horizon, s.glow[0], s.glow[1], s.floor_scale / 1.2, s.floor_reflect, s.lights.key_dir[0] / 1.0]
    return np.asarray(v, np.float32)


def stage_thumbnail(s: StageGenome, size: int = 64) -> np.ndarray:
    """A numpy render of the sky gradient, the background layers and the floor, in luminance."""
    lum = lambda c: 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]  # noqa: E731
    yy, xx = np.mgrid[0:size, 0:size] / (size - 1)
    up = 1 - yy
    sky = np.where(up > s.horizon, lum(s.mid) + (lum(s.top) - lum(s.mid)) * (up - s.horizon) / max(1 - s.horizon, 1e-6), lum(s.bot) + (lum(s.mid) - lum(s.bot)) * up / max(s.horizon, 1e-6))
    img = sky + 0.35 * np.exp(-(((xx - s.glow[0]) ** 2 + (up - s.glow[1]) ** 2) * 9))
    for kind, col, (a, b, speed, w) in s.layers:
        c = lum(col)
        if kind == 1:
            band = np.exp(-((up - b - 0.1) ** 2) * 40) * (np.sin(xx * a * 9 + speed) > 0.2)
            img = img * (1 - w * 0.6 * band) + c * w * 0.6 * band
        elif kind == 2:
            hill = b + 0.05 * np.sin(xx * a * 8) + 0.03 * np.sin(xx * a * 18 + 1.3)
            img = np.where(up < hill, img * (1 - w) + c * w, img)
        elif kind == 3:
            img = img + (((np.floor(xx * a * 20) + np.floor(yy * a * 20)) % 7 == 0) * 0.35 * c * (up > 0.3))
        elif kind == 4:
            img = img + 0.25 * w * (np.floor((xx + yy * 0.6) * a * 4) % 2) * (c - 0.5)
        else:
            img = img + 0.3 * w * ((np.hypot((xx * a * 8) % 1 - 0.5, (yy * a * 8) % 1 - 0.5) < 0.3) * c)
    floor = lum(s.floor) + (lum(s.floor2) - lum(s.floor)) * (((np.floor(xx * s.floor_scale * 8) + np.floor(yy * 8)) % 2) if s.floor_kind == "checker" else (np.floor(xx * s.floor_scale * 8) % 2) * (s.floor_kind == "stripes"))
    img = np.where(yy > 0.78, floor, img)
    return np.clip(img, 0, 1) * 255


def draw_stage(registry: VisualRegistry, rng: random.Random, threshold: float = 0.45):
    """A stage seed whose sky, layers and floor differ from every earlier stage. Returns (Drawn, seed)."""
    def make(r: random.Random):
        seed = r.randrange(1 << 30)
        stage = sample_stage(seed)
        vec = stage_vector(stage)
        return vec, dhash_gray(stage_thumbnail(stage)), np.round(vec, 4).tobytes(), seed

    drawn = registry.draw("stage", make, rng, threshold)
    return drawn, drawn.payload
