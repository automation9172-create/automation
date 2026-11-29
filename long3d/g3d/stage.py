"""Stage genome: sky, parallax layers, floor, lights and animated ambient details, all sampled per Short."""
from __future__ import annotations

from dataclasses import dataclass, field
import colorsys

import numpy as np
from PIL import Image, ImageDraw

from ..creative import P, Sampler
from .inflate import InflateParams, inflate_image
from .material import Material
from .mesh import Mesh
from .toy import Lights

AMBIENT_KINDS = ["balloon", "star", "bubble", "petal", "confetti"]
SCHEMES = ["analogous", "complementary", "triadic", "split"]
FLOORS = ["plain", "checker", "stripes"]


def _hsv(h: float, s: float, v: float) -> tuple[float, float, float]:
    return colorsys.hsv_to_rgb(h % 1.0, min(1.0, max(0.0, s)), min(1.0, max(0.0, v)))


@dataclass
class StageGenome:
    scheme: str
    hue: float
    top: tuple[float, float, float]
    mid: tuple[float, float, float]
    bot: tuple[float, float, float]
    horizon: float
    glow: tuple[float, float]
    glow_col: tuple[float, float, float]
    layers: list[tuple[int, tuple[float, float, float], tuple[float, float, float, float]]]
    floor: tuple[float, float, float]
    floor2: tuple[float, float, float]
    floor_kind: str
    floor_scale: float
    floor_reflect: float
    lights: Lights
    ambient_kind: str
    ambient_count: int
    ambient_speed: float
    accent_hues: list[float] = field(default_factory=list)
    palette_family: int = 0


def sample_stage(seed: int, family: int | None = None) -> StageGenome:
    """``family`` (0-5) restricts the base hue to one sixth of the colour wheel, so a day's Shorts can differ in palette."""
    s = Sampler(seed)
    hue = float(s.get(P("stage_hue", 0.0, 1.0)))
    if family is not None:
        hue = (family + min(hue, 0.999)) / 6.0
    scheme = str(s.get(P("stage_scheme", choices=SCHEMES)))
    offsets = {"analogous": [0.0, 0.08, -0.08], "complementary": [0.0, 0.5, 0.5], "triadic": [0.0, 0.33, 0.66], "split": [0.0, 0.42, 0.58]}[scheme]
    sat = float(s.get(P("stage_sat", 0.35, 0.7)))
    top = _hsv(hue + offsets[1] * 0.3, sat + 0.15, float(s.get(P("top_v", 0.62, 0.85))))
    mid = _hsv(hue, sat * 0.6, float(s.get(P("mid_v", 0.85, 0.98))))
    bot = _hsv(hue + offsets[2] * 0.2, sat * 0.3, 0.98)
    layer_defs = []
    for i in range(3):
        kind = int(s.get(P(f"layer_kind_{i}", choices=[1, 2, 3, 4, 5])))
        col = _hsv(hue + offsets[i % 3] + 0.05 * i, sat * float(s.get(P(f"layer_sat_{i}", 0.4, 0.9))), float(s.get(P(f"layer_v_{i}", 0.7, 1.0))))
        params = (float(s.get(P(f"layer_a_{i}", 0.8, 4.0))), float(s.get(P(f"layer_b_{i}", 0.15, 0.5))), float(s.get(P(f"layer_speed_{i}", 0.02, 0.3))) * (i + 1), float(s.get(P(f"layer_w_{i}", 0.3, 0.9))))
        layer_defs.append((kind, col, params))
    floor_hue = hue + offsets[1]
    key_angle = float(s.get(P("key_angle", -0.9, 0.9)))
    warm = float(s.get(P("light_warm", 0.0, 0.12)))
    lights = Lights(
        key_dir=(key_angle, float(s.get(P("key_height", 0.7, 1.2))), 0.7),
        key_col=_hsv(warm, 0.15, float(s.get(P("key_v", 0.75, 0.95)))),
        fill_col=_hsv(hue + 0.5, 0.3, float(s.get(P("fill_v", 0.4, 0.6)))),
        sky=_hsv(hue, 0.2, 0.6), ground=_hsv(floor_hue, 0.2, 0.4),
    )
    return StageGenome(
        scheme=scheme, hue=hue, top=top, mid=mid, bot=bot, horizon=float(s.get(P("horizon", 0.3, 0.5))),
        glow=(float(s.get(P("glow_x", 0.2, 0.8))), float(s.get(P("glow_y", 0.6, 0.9)))), glow_col=_hsv(warm, 0.25, 1.0),
        layers=layer_defs, floor=_hsv(floor_hue, 0.3, float(s.get(P("floor_v", 0.8, 0.95)))), floor2=_hsv(floor_hue + 0.05, 0.4, float(s.get(P("floor2_v", 0.7, 0.9)))),
        floor_kind=str(s.get(P("floor_kind", choices=FLOORS))), floor_scale=float(s.get(P("floor_scale", 0.4, 1.2))),
        floor_reflect=float(s.get(P("floor_reflect", 0.35, 0.75))), lights=lights,
        ambient_kind=str(s.get(P("ambient_kind", choices=AMBIENT_KINDS))), ambient_count=int(s.get(P("ambient_count", 7, 16, integer=True))),
        ambient_speed=float(s.get(P("ambient_speed", 0.12, 0.4))), accent_hues=[hue + o for o in offsets], palette_family=int(hue * 6) % 6,
    )


def ambient_picture(kind: str) -> np.ndarray:
    """A small white RGBA silhouette for one ambient item; the shader tints it."""
    size = 128
    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    white = (255, 255, 255, 255)
    if kind == "balloon":
        draw.ellipse((26, 8, 102, 98), fill=white)
        draw.polygon([(64, 96), (54, 114), (74, 114)], fill=white)
    elif kind == "star":
        points = [(64 + (56 if i % 2 == 0 else 24) * np.sin(i * np.pi / 5), 68 - (56 if i % 2 == 0 else 24) * np.cos(i * np.pi / 5)) for i in range(10)]
        draw.polygon(points, fill=white)
    elif kind == "bubble":
        draw.ellipse((12, 12, 116, 116), fill=white)
    elif kind == "petal":
        draw.ellipse((40, 8, 88, 120), fill=white)
    else:
        draw.rounded_rectangle((30, 40, 98, 88), radius=10, fill=white)
    return np.asarray(image)


@dataclass
class AmbientItem:
    x: float
    z: float
    y0: float
    speed: float
    sway: float
    phase: float
    size: float
    tint: tuple[float, float, float]
    spin: float


class Ambient:
    """Drifting decorations: one shared inflated mesh, many animated instances."""

    def __init__(self, genome: StageGenome, seed: int, spread: float = 1.0) -> None:
        """``spread`` widens the area the items drift through (landscape video needs about 1.6)."""
        s = Sampler(seed + 99)
        params = InflateParams(0.25, 0.8, 0.2, 0.8, 0.0, 0.0, 0.0, 0.0, 4.0, False, "solid")
        self.mesh: Mesh = inflate_image(ambient_picture(genome.ambient_kind), params, seed, 1.0, res=64)
        self.kind = genome.ambient_kind
        self.items = [
            AmbientItem(
                x=float(s.get(P("amb_x", -2.4, 2.4))) * spread, z=float(s.get(P("amb_z", -4.0, -0.8))), y0=float(s.get(P("amb_y", 0.0, 6.0))),
                speed=genome.ambient_speed * float(s.get(P("amb_rate", 0.6, 1.4))) * (-1.0 if self.kind in ("confetti", "petal") else 1.0),
                sway=float(s.get(P("amb_sway", 0.1, 0.5))), phase=float(s.get(P("amb_phase", 0.0, 6.28))), size=float(s.get(P("amb_size", 0.25, 0.6))),
                tint=_hsv(genome.accent_hues[i % len(genome.accent_hues)] + float(s.get(P("amb_hue", -0.05, 0.05))), 0.6, 0.95),
                spin=float(s.get(P("amb_spin", 20.0, 90.0))),
            )
            for i in range(genome.ambient_count)
        ]

    def placement(self, item: AmbientItem, t: float) -> tuple[float, float, float, float]:
        span = 7.0
        y = (item.y0 + item.speed * t * 3.0) % span - 0.6
        x = item.x + item.sway * np.sin(t * 1.3 + item.phase)
        return x, y, item.z, item.spin * t + item.phase * 20

    def material(self, item: AmbientItem) -> Material:
        return Material(tint=item.tint, spec=0.5, rim=0.3)
