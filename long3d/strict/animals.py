"""animal_toy: four-legged animals with named parts, after abc-engine v3's animal_toy grammar.

Identity is kept per species (ears, tail, snout, horns, mane, trunk, body and leg proportions); everything else is sampled.
Proportions follow v3: body ``b_len x b_h x b_w`` with legs of real thickness (capsule radius 0.08-0.2) and a head sized
against the body. Parts are named (body, head, snout, ear, tail, leg, horn, neck, mane, trunk, ...) so the identity check can
count them. The animal faces +z, like v3; the contact sheet views it from the front-left.
"""
from __future__ import annotations

import colorsys
import math
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import Mesh, merge
from .identity import NamedParts
from .kits import ball, cone, ellipsoid, limb, place

EARS = ["pointy", "tall_pointy", "round", "small_round", "big_round", "long", "floppy"]
TAILS = ["stub", "long", "curly", "bushy", "pom", "thin_tuft"]
PATTERNS = ["solid", "spots", "stripes", "patches", "belly", "socks", "gradient"]
Range = tuple[float, float]

# defaults (v3 AnimalToy spec ranges) and per-species identity restrictions
DEFAULT: dict[str, object] = dict(
    b_len=(0.8, 1.4), b_h=(0.55, 0.95), b_w=(0.55, 0.9), b_round=(0.55, 1.0), h_size=(0.55, 0.95), h_wide=(0.9, 1.25), neck=(0.0, 0.25), snout_len=(0.0, 0.6), snout_w=(0.3, 0.6),
    ear_type=EARS, ear_size=(0.15, 0.5), ear_spread=(0.4, 0.75), tail_type=TAILS, tail_len=(0.3, 1.0), leg_len=(0.12, 0.55), leg_thick=(0.08, 0.2), foot=["round", "boot", "paw"],
    horn=["none"], mane=["none"], trunk=["none"], pattern=["solid", "spots", "patches", "belly", "gradient"], hue=(0.0, 1.0), sat=(0.0, 0.95), val=(0.25, 1.0),
)
HUE_BROWN: Range = (0.05, 0.10)
SPECIES: dict[str, dict] = {
    "cat": dict(ear_type=["pointy", "tall_pointy"], tail_type=["long", "curly", "bushy", "thin_tuft"], snout_len=(0.0, 0.05), h_wide=(1.05, 1.3), h_size=(0.7, 0.95), leg_len=(0.1, 0.28),
                b_len=(0.8, 1.1), leg_thick=(0.09, 0.13), ear_size=(0.3, 0.5), pattern=["solid", "stripes", "patches", "belly"], hue=(0.05, 0.11), sat=(0.0, 0.85), val=(0.2, 0.95)),
    "dog": dict(ear_type=["floppy", "pointy"], tail_type=["long", "curly", "bushy"], snout_len=(0.3, 0.5), h_wide=(0.8, 1.0), h_size=(0.55, 0.75), leg_len=(0.24, 0.4), leg_thick=(0.07, 0.11), b_len=(1.0, 1.35),
                b_h=(0.5, 0.7), b_w=(0.45, 0.6), neck=(0.05, 0.15), ear_size=(0.25, 0.4), hue=(0.06, 0.11), sat=(0.0, 0.8), val=(0.2, 1.0), pattern=["solid", "patches", "belly", "socks"]),
    "horse": dict(ear_type=["pointy"], tail_type=["long", "bushy"], snout_len=(0.75, 1.0), mane=["ring"], leg_len=(0.5, 0.65), leg_thick=(0.06, 0.09), b_len=(1.05, 1.35),
                  b_h=(0.55, 0.72), b_w=(0.45, 0.6), h_size=(0.55, 0.7), h_wide=(0.55, 0.7), neck=(0.4, 0.55), hue=HUE_BROWN, sat=(0.2, 0.85), val=(0.15, 0.85), pattern=["solid", "socks", "gradient"], foot=["boot"]),
    "giraffe": dict(ear_type=["small_round", "round"], tail_type=["thin_tuft"], snout_len=(0.15, 0.3), horn=["short"], leg_len=(0.7, 0.9), leg_thick=(0.06, 0.08), b_len=(0.85, 1.05),
                    b_h=(0.55, 0.7), b_w=(0.4, 0.55), h_size=(0.4, 0.55), h_wide=(0.7, 0.9), neck=(0.95, 1.25), hue=(0.09, 0.13), sat=(0.4, 0.6), val=(0.85, 1.0), pattern=["patches"], foot=["boot"]),
    "goat": dict(ear_type=["pointy", "round"], tail_type=["stub"], snout_len=(0.25, 0.4), horn=["curved"], leg_len=(0.28, 0.42), leg_thick=(0.06, 0.09), b_len=(0.9, 1.15),
                 b_h=(0.55, 0.7), b_w=(0.4, 0.55), h_size=(0.5, 0.65), h_wide=(0.75, 0.95), neck=(0.1, 0.2), hue=(0.08, 0.12), sat=(0.0, 0.4), val=(0.45, 1.0), pattern=["solid", "patches", "belly"], foot=["boot"]),
    "lion": dict(ear_type=["small_round", "round"], tail_type=["thin_tuft"], snout_len=(0.1, 0.25), mane=["fluffy", "ring"], hue=(0.09, 0.13), leg_len=(0.2, 0.34), pattern=["solid", "belly"]),
    "tiger": dict(ear_type=["small_round", "round"], tail_type=["long"], snout_len=(0.12, 0.25), pattern=["stripes"], hue=(0.07, 0.10), leg_len=(0.2, 0.34), sat=(0.7, 0.95), val=(0.85, 1.0)),
    "zebra": dict(ear_type=["pointy", "tall_pointy"], tail_type=["thin_tuft"], snout_len=(0.3, 0.5), mane=["ring"], pattern=["stripes"], leg_len=(0.3, 0.5), sat=(0.0, 0.15), val=(0.9, 1.0), neck=(0.15, 0.25)),
    "rabbit": dict(ear_type=["long"], tail_type=["pom"], snout_len=(0.0, 0.12), ear_size=(0.4, 0.6), hue=(0.08, 0.12), leg_len=(0.12, 0.25), pattern=["solid", "belly"]),
    "monkey": dict(ear_type=["round", "big_round"], tail_type=["long", "curly"], snout_len=(0.05, 0.18), hue=(0.06, 0.10), leg_len=(0.2, 0.35), pattern=["solid", "belly"]),
    "elephant": dict(ear_type=["big_round"], tail_type=["thin_tuft", "stub"], snout_len=(0.0, 0.1), trunk=["long"], ear_size=(0.4, 0.6), leg_thick=(0.14, 0.2), b_h=(0.85, 1.0), hue=(0.58, 0.64),
                     sat=(0.05, 0.2), val=(0.5, 0.75), leg_len=(0.25, 0.4), pattern=["solid", "gradient"]),
    "yak": dict(ear_type=["round", "small_round"], tail_type=["thin_tuft"], snout_len=(0.15, 0.3), horn=["curved"], b_h=(0.8, 0.95), b_len=(1.0, 1.3), leg_len=(0.1, 0.22), hue=(0.05, 0.1),
                sat=(0.2, 0.6), val=(0.15, 0.45), pattern=["solid", "patches"]),
    "unicorn": dict(ear_type=["pointy", "tall_pointy"], tail_type=["bushy", "long"], snout_len=(0.4, 0.6), mane=["fluffy", "ring"], leg_len=(0.38, 0.55), b_len=(1.05, 1.4), neck=(0.12, 0.25),
                    pattern=["solid", "gradient"], sat=(0.0, 0.3), val=(0.88, 1.0), foot=["boot"], unicorn=[True]),
}


def _pick(rng: random.Random, species: str, key: str):
    options = SPECIES[species].get(key, DEFAULT[key])
    if isinstance(options, tuple):
        return rng.uniform(*options)
    return rng.choice(options)


def hsv(h: float, s: float, v: float):
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v)))
    return (r, g, b, 1.0)


def _colour_fn(pattern: str, fur, fur2, belly, rng: random.Random, leg_len: float, total_h: float):
    seed = rng.randrange(9999)
    fur, fur2, belly = np.array(fur), np.array(fur2), np.array(belly)
    scale = rng.uniform(3.0, 8.0)

    def fn(mesh: Mesh) -> Mesh:
        pos = mesh.pos
        rgb = np.tile(fur, (len(pos), 1))
        nrm = mesh.with_normals().nrm
        if pattern == "belly":
            m = np.clip(-nrm[:, 1] * 2.0 - 0.1, 0, 1)[:, None]
            rgb = rgb * (1 - m) + belly * m
        elif pattern == "spots":
            rgb = np.where((P.value_noise3(pos * scale * 0.9, seed) > 0.55)[:, None], fur2, rgb)
        elif pattern == "patches":
            rgb = np.where((P.value_noise3(pos * scale * 0.45, seed) > 0.12)[:, None], fur2, rgb)
        elif pattern == "stripes":
            band = np.sin(pos[:, 2] * scale * 2.2 + 3.0 * np.sin(pos[:, 1] * 3.0 + seed)) > 0.35
            rgb = np.where(band[:, None], fur2, rgb)
        elif pattern == "socks":
            rgb = np.where((pos[:, 1] < leg_len * 0.42)[:, None], fur2, rgb)
        elif pattern == "gradient":
            u = np.clip(pos[:, 1] / max(total_h, 1e-6), 0, 1)[:, None]
            rgb = rgb * (1 - 0.6 * u) + fur2 * (0.6 * u)
        mesh.col = rgb.astype(np.float32)
        return mesh
    return fn


def _ear(kind: str, size: float, colour, pos, tilt, side: float) -> Mesh:
    if kind in ("pointy", "tall_pointy"):
        h = size * (1.0 if kind == "pointy" else 1.5)
        return cone(size * 0.45, h, colour, pos, (0, 0, tilt * side))
    if kind in ("round", "small_round", "big_round"):
        r = size * {"round": 0.5, "small_round": 0.38, "big_round": 0.75}[kind]
        return ellipsoid((r, r, r * 0.35), colour, pos, (0, side * 20, 0))
    if kind == "long":
        return ellipsoid((size * 0.2, size * 1.1, size * 0.13), colour, (pos[0], pos[1] + size * 0.9, pos[2]), (side * 10, 0, tilt * side * 0.4))
    return ellipsoid((size * 0.2, size * 0.7, size * 0.35), colour, (pos[0] + side * size * 0.25, pos[1] - size * 0.35, pos[2]), (0, 0, side * 14))


def _tail(kind: str, root, length: float, up: float, fur, tuft) -> Mesh:
    x, y, z = root
    if kind == "stub":
        return ball(0.07, fur, (x, y + 0.03, z - 0.03), 8)
    if kind == "pom":
        return ball(0.11, tuft, (x, y + 0.03, z - 0.05), 10)
    if kind == "bushy":
        return ellipsoid((0.09, 0.09, 0.3 * length), fur, (x, y + 0.04, z - 0.28 * length), (-12, 0, 0))
    if kind == "curly":
        t = np.linspace(0, 1, 14)
        return limb(np.stack([x + 0.0 * t, y + 0.28 * length * np.sin(t * 3.4), z - 0.08 - 0.22 * length * (1 - np.cos(t * 3.4)) * 0.5], 1), 0.04, fur, 8)
    path = [(x, y, z), (x, y + 0.05 * up, z - 0.3 * length), (x, y - 0.18 * length + 0.2 * up, z - 0.55 * length)]
    mesh = limb(path, lambda u: 0.045 * (1 - 0.35 * u), fur, 8)
    if kind in ("thin_tuft", "long") and tuft is not None and kind == "thin_tuft":
        return merge([mesh, ball(0.07, tuft, path[-1], 8)])
    return mesh


def animal(rng: random.Random, species: str) -> tuple[Mesh, list[float], NamedParts]:
    s = species
    bl, bh, bw = _pick(rng, s, "b_len"), _pick(rng, s, "b_h"), _pick(rng, s, "b_w")
    leg_len, lt = _pick(rng, s, "leg_len"), _pick(rng, s, "leg_thick")
    h_size, h_wide, neck = _pick(rng, s, "h_size"), _pick(rng, s, "h_wide"), _pick(rng, s, "neck")
    hue, sat, val = _pick(rng, s, "hue"), _pick(rng, s, "sat"), _pick(rng, s, "val")
    fur = hsv(hue, sat, val)
    if s == "zebra":
        fur2 = hsv(0.0, 0.0, 0.1)
    elif s == "tiger":
        fur2 = hsv(0.06, 0.6, 0.12)
    elif s == "giraffe":
        fur2 = hsv(0.07, 0.75, rng.uniform(0.28, 0.42))
    else:   # patches and spots: a darker shade of the same coat, or a pale one
        fur2 = hsv(hue + rng.uniform(-0.02, 0.02), min(1.0, sat * rng.uniform(0.7, 1.1)), val * rng.choice([rng.uniform(0.3, 0.55), min(1.0, val * 1.0 + 0.45)]))
    belly = tuple(min(1.0, c * 0.4 + 0.58) for c in fur[:3]) + (1.0,)
    pattern = _pick(rng, s, "pattern")
    total_h = leg_len + bh + h_size * bh
    paint = _colour_fn(pattern, fur, fur2, belly, rng, leg_len, total_h)
    parts: NamedParts = []
    round_ = rng.uniform(0.7, 1.0)
    body = paint(place(P.superellipsoid(1, 1, 1, round_, round_, 14, 28).colored(fur), (0, leg_len + bh / 2, 0), (0, 0, 0), (bw / 2, bh / 2, bl / 2)))
    parts.append(("body", body))
    hs = h_size * bh
    hy = leg_len + bh * rng.uniform(0.58, 0.66) + neck * bh
    hz = bl / 2 - hs * rng.uniform(0.02, 0.09) + (neck * bh * 0.25 if s in ("giraffe", "horse") else 0.0)
    ha, hb, hc = hs * h_wide / 2, hs / 2, hs / 2
    head = paint(place(P.superellipsoid(1, 1, 1, 0.9, 0.9, 12, 22).colored(fur), (0, hy, hz), (0, 0, 0), (ha, hb, hc)))
    parts.append(("head", head))
    if neck > 0.2:   # a neck that reads as one: a tapered tube from the shoulders to the head
        base = (0, leg_len + bh * 0.72, bl / 2 * 0.62)
        mid = (0, (base[1] + hy) / 2 + 0.02, (base[2] + hz) / 2)
        parts.append(("neck", paint(limb([base, mid, (0, hy - hb * 0.4, hz - hc * 0.3)], lambda u: max(ha, bw * 0.28) * (1.0 - 0.38 * u) * (0.8 if s == "giraffe" else 1.0), fur, 14))))
    snout_len = _pick(rng, s, "snout_len")
    nose_c = (0, hy - hb * 0.22, hz + hc * 0.94)
    if snout_len > 0.03:
        sw = _pick(rng, s, "snout_w")
        parts.append(("snout", ellipsoid((sw * ha, hb * 0.5, snout_len * hs * 0.5 + 0.02), belly if sat > 0.15 or s in ("dog", "cat") else fur, (0, hy - hb * 0.28, hz + hc * 0.9 + snout_len * hs * 0.22))))
        nose_c = (0, hy - hb * 0.2, hz + hc * 0.9 + snout_len * hs * 0.5 + 0.03)
    parts.append(("nose", ball(hs * 0.08, (0.08, 0.05, 0.06, 1.0), nose_c, 8)))
    # eyes
    for sgn in (-1, 1):
        parts.append(("eye", ball(hs * 0.1, (1, 1, 1, 1), (sgn * ha * 0.5, hy + hb * 0.25, hz + hc * 0.8), 8)))
        parts.append(("pupil", ball(hs * 0.055, (0.03, 0.03, 0.05, 1.0), (sgn * ha * 0.5, hy + hb * 0.25, hz + hc * 0.8 + hs * 0.07), 6)))
    # ears
    ear_kind, ear_size = _pick(rng, s, "ear_type"), _pick(rng, s, "ear_size") * hs * 1.6
    for sgn in (-1, 1):
        at = (sgn * ha * _pick(rng, s, "ear_spread"), hy + hb * 0.62, hz - hc * 0.15)
        parts.append(("ear", _ear(ear_kind, ear_size, fur, at, rng.uniform(-10, 25), sgn)))
        if ear_kind in ("pointy", "tall_pointy", "round", "big_round", "long"):
            inner = _ear(ear_kind, ear_size * 0.6, hsv(0.97, 0.35, 0.95), (at[0], at[1] + ear_size * 0.05, at[2] + hc * 0.1), 0, sgn)
            parts.append(("ear_in", inner))
    # horns, mane, trunk, beard
    horn = _pick(rng, s, "horn")
    if horn != "none":
        hz2 = hs * rng.uniform(0.7, 0.95) if horn != "short" else hs * rng.uniform(0.45, 0.6)
        for sgn in (-1, 1):
            base = (sgn * ha * 0.5, hy + hb * 0.78, hz)
            if horn == "curved":
                path = [base, (base[0] + sgn * 0.04, base[1] + hz2 * 0.6, base[2] - hz2 * 0.3), (base[0] + sgn * 0.08, base[1] + hz2 * 0.9, base[2] - hz2 * 0.8)]
                parts.append(("horn", limb(path, lambda u: 0.05 * (1 - 0.8 * u), hsv(0.12, 0.25, 0.85), 8)))
            else:
                parts.append(("horn", merge([limb([base, (base[0], base[1] + hz2, base[2])], 0.04, fur, 8), ball(0.055, hsv(0.07, 0.6, 0.25), (base[0], base[1] + hz2, base[2]), 8)])))
    mane = _pick(rng, s, "mane")
    if mane != "none":
        mane_c = hsv(hue + rng.uniform(-0.03, 0.03), min(1, sat + 0.1), val * rng.uniform(0.3, 0.7)) if s != "zebra" else hsv(0, 0, 0.1)
        if mane == "ring" and neck > 0.2:   # a row of tufts along the back of the neck, from the poll to the withers
            for k in range(7):
                t = k / 6
                parts.append(("mane", ellipsoid((hs * 0.13, hs * 0.2, hs * 0.1), mane_c, (0.0, hy + hb * 0.55 - t * (hy + hb * 0.55 - (leg_len + bh * 0.95)), hz - hc * 0.5 - t * (hz - hc * 0.5 - bl * 0.18)))))
        elif mane == "ring":
            for k in range(6):
                parts.append(("mane", ellipsoid((hs * 0.14, hs * 0.22, hs * 0.12), mane_c, (0.0, hy + hb * 0.5 - k * hs * 0.05, hz - hc * 0.3 - k * hs * 0.1))))
        else:
            for k in range(12):
                a2 = math.pi * 2 * k / 12
                parts.append(("mane", ball(hs * 0.26, mane_c, (math.cos(a2) * ha * 0.9, hy + math.sin(a2) * hb * 0.9, hz - hc * 0.25), 8)))
    if _pick(rng, s, "trunk") != "none":
        parts.append(("trunk", limb([(0, hy - hb * 0.3, hz + hc * 0.8), (0, hy - hb * 1.3, hz + hc * 1.5), (0, hy - hb * 2.3, hz + hc * 1.6)], lambda u: hb * 0.62 * (1 - 0.5 * u), fur, 12)))
        for sgn in (-1, 1):
            parts.append(("tusk", cone(0.04, 0.2, hsv(0.12, 0.1, 0.97), (sgn * ha * 0.55, hy - hb * 0.6, hz + hc * 0.6), (70, 0, 0))))
    if s == "goat":
        parts.append(("beard", cone(0.05, 0.14, hsv(0.1, 0.05, 0.95), (0, hy - hb * 0.85, hz + hc * 0.9), (0, 0, 180))))
    if s == "unicorn":
        parts.append(("horn", cone(hs * 0.09, hs * 0.8, hsv(0.12, 0.45, 1.0), (0, hy + hb * 0.8, hz + hc * 0.4), (20, 0, 0))))
    if s == "yak":   # long shaggy skirt along the belly (v3 fringe parts)
        for k in range(rng.randint(6, 10)):
            side = -1 if k % 2 == 0 else 1
            z = bl * (-0.4 + 0.8 * (k // 2) / 4)
            parts.append(("fringe", ellipsoid((bw * 0.1, bh * 0.34, bl * 0.09), tuple(c * 0.8 for c in fur[:3]) + (1.0,), (side * bw * 0.44, leg_len + bh * 0.12, z), (0, 0, side * 10))))
    # tail
    tail_kind = _pick(rng, s, "tail_type")
    parts.append(("tail", _tail(tail_kind, (0, leg_len + bh * rng.uniform(0.5, 0.6), -bl / 2 + 0.03), rng.uniform(0.3, 1.0), rng.uniform(-0.2, 0.7), fur, fur2)))
    # legs: real thickness, set under the body corners
    foot = _pick(rng, s, "foot")
    hoof = hsv(0.07, 0.4, 0.15) if s in ("horse", "giraffe", "goat", "zebra", "unicorn") else None
    for sx in (-1, 1):
        for sz in (-1, 1):
            lx, lz = sx * bw * rng.uniform(0.24, 0.32), sz * bl * rng.uniform(0.23, 0.31)
            leg = paint(limb([(lx, leg_len + lt, lz), (lx, lt, lz)], lt, fur, 10))
            parts.append(("leg", leg))
            if foot in ("boot", "paw") or hoof is not None:
                parts.append(("foot", ellipsoid((lt * 1.2, lt * 0.62, lt * 1.5), hoof or (fur2 if foot == "boot" else fur), (lx, lt * 0.55, lz + lt * 0.3))))
    mesh = merge([m for _n, m in parts])
    return mesh, [bl, bh, bw, leg_len, lt, h_size, neck, hue, sat, val], parts


def make(species: str):
    def generator(rng: random.Random):
        mesh, params, parts = animal(rng, species)
        return mesh, params, parts
    return generator


ANIMALS = {name: make(name) for name in SPECIES}
