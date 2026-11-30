"""Batch 2 of the object generators: bus, candle, cat, eagle, elephant, envelope, fan, fish, goat, guitar, house, gift, helicopter."""
from __future__ import annotations

import math
import random

import numpy as np

from ..g3d.mesh import merge
from .batches import quadruped
from .kits import ball, box, cone, disc, ellipsoid, hsv, limb, place, stripes, wheel
from .objects import GENERATORS


def bus(rng: random.Random):
    c = rng.choice([hsv(0.13, 0.95, 1.0), hsv(0.0, 0.8, 0.85), hsv(0.58, 0.7, 0.8), hsv(0.33, 0.7, 0.65)])
    glass, length = hsv(0.58, 0.4, 0.4), rng.uniform(1.5, 1.9)
    parts = [box((length, 0.62, 0.62), c, (0, 0.46, 0), roundness=0.3), box((length * 1.01, 0.08, 0.64), hsv(0, 0, 0.15), (0, 0.25, 0), roundness=0.1)]
    count = int(length * 3.4)
    for k in range(count):
        x = -length / 2 + (k + 0.8) * (length / (count + 0.4)) * 0.97
        parts.append(box((length / (count + 1.5), 0.2, 0.64), glass, (x, 0.58, 0), roundness=0.3))
    parts.append(box((0.04, 0.3, 0.64), glass, (length / 2, 0.5, 0), roundness=0.2))
    for sx in (-0.33, 0.33):
        for sz in (-0.3, 0.3):
            parts.append(wheel(0.14, 0.12, hsv(0, 0, 0.08), hsv(0, 0, 0.75), (sx * length, 0.14, sz)))
    for sz in (-0.2, 0.2):
        parts.append(ball(0.05, hsv(0.15, 0.5, 1.0), (length / 2 + 0.01, 0.3, sz), 8))
    return merge(parts), [length, c[0], c[1]]


def candle(rng: random.Random):
    wax, h = hsv(rng.random(), rng.uniform(0.0, 0.5), rng.uniform(0.85, 1.0)), rng.uniform(0.6, 0.85)
    parts = [disc(0.2, h, wax, (0, h / 2, 0), segments=32), disc(0.42, 0.05, hsv(0.1, 0.5, 0.75), (0, 0.025, 0), segments=32), limb([(0, h, 0), (0, h + 0.09, 0)], 0.014, hsv(0, 0, 0.1), 6)]
    for _ in range(rng.randint(1, 3)):
        a = rng.uniform(0, 6.28)
        parts.append(ellipsoid((0.035, rng.uniform(0.08, 0.16), 0.035), wax, (0.2 * math.cos(a), h - 0.05, 0.2 * math.sin(a))))
    parts.append(ellipsoid((0.065, 0.14, 0.065), hsv(0.12, 0.95, 1.0), (0, h + 0.2, 0)))
    parts.append(ellipsoid((0.035, 0.08, 0.035), hsv(0.16, 0.4, 1.0), (0, h + 0.18, 0)))
    return merge(parts), [h, wax[0], wax[1]]


def cat(rng: random.Random):
    fur = rng.choice([hsv(0.08, 0.7, 0.9), hsv(0.0, 0.0, 0.25), hsv(0.1, 0.1, 0.9), hsv(0.07, 0.4, 0.55), hsv(0.0, 0.0, 0.6)])
    spec = dict(body=(0.38, 0.2, 0.17), leg=(0.2, 0.06), fur=fur, belly=hsv(0.1, 0.1, 0.95), head=0.19, snout=(0.05, 0.05), ears="point", ear_size=0.2, tail="none",
                neck=0.03, neck_angle=40, pattern=rng.choice([None, "stripes"]), pattern_colour=hsv(0.07, 0.4, 0.2), count=9, width=0.3)
    mesh = quadruped(rng, spec)
    tail = limb([(-0.37, 0.38, 0), (-0.55, 0.5, 0), (-0.6, 0.75, 0), (-0.5, 0.92, 0)], 0.04, fur, 8)
    return merge([mesh, tail]), [fur[0], fur[1], fur[2], float(spec["pattern"] is None)]


def bird(rng: random.Random, spec: dict):
    c, belly, beak = spec["body"], spec.get("belly", spec["body"]), spec.get("beak", hsv(0.12, 0.9, 1.0))
    sx, sy, sz = spec["size"]
    tilt = spec.get("tilt", 20)
    parts = [ellipsoid(spec["size"], c, (0, 0.5, 0), (0, 0, tilt)), ellipsoid((sx * 0.8, sy * 0.75, sz * 0.8), belly, (sx * 0.1, 0.45 - 0.04, 0.0), (0, 0, tilt))]
    hx, hy = sx * 0.75 * math.cos(math.radians(tilt)) + 0.05, 0.5 + sy * 0.85
    neck = spec.get("neck", 0.0)
    if neck > 0:
        parts.append(limb([(sx * 0.5, 0.55, 0), (sx * 0.55, 0.55 + neck / 2, 0), (hx + 0.1, 0.55 + neck, 0)], 0.08, c, 10))
        hy, hx = 0.55 + neck + 0.05, hx + 0.1
    hr = spec["head"]
    parts.append(ball(hr, spec.get("head_colour", c), (hx, hy, 0), 12))
    parts.append(cone(hr * 0.45, hr * 1.2, beak, (hx + hr * 0.8, hy - hr * 0.1, 0), (0, 0, -90)))
    for z in (-1, 1):
        parts.append(ball(hr * 0.22, (1, 1, 0.8, 1), (hx + hr * 0.5, hy + hr * 0.2, z * hr * 0.7), 8))
        parts.append(ball(hr * 0.11, (0.02, 0.02, 0.04, 1), (hx + hr * 0.62, hy + hr * 0.2, z * hr * 0.82), 8))
        spread = spec.get("spread", 0.0)
        parts.append(ellipsoid((sx * 0.9 + spread * 0.5, 0.05, sy * 0.7 + spread), spec.get("wing", c), (0, 0.55, z * (sz * 0.85 + spread * 0.55)), (z * (10 + spread * 40), 0, -5)))
    parts.append(ellipsoid((0.22, 0.03, 0.12), spec.get("tail", spec.get("wing", c)), (-sx * 0.95, 0.42, 0), (0, 0, 12)))
    leg_c, leg_len = spec.get("leg", hsv(0.1, 0.8, 0.9)), spec.get("leg_len", 0.3)
    for z in (-0.12, 0.12):
        parts.append(limb([(0, 0.5 - sy * 0.6, z), (0.02, leg_len / 2, z), (0.07, 0.02, z)], 0.02, leg_c, 6))
        parts.append(ellipsoid((0.09, 0.015, 0.05), leg_c, (0.1, 0.02, z)))
    return merge(parts)


def eagle(rng: random.Random):
    brown, white = hsv(0.07, 0.55, 0.3), hsv(0.0, 0.0, 0.97)
    spec = dict(size=(0.34, 0.22, 0.2), body=brown, belly=hsv(0.08, 0.4, 0.45), head=0.12, head_colour=white, beak=hsv(0.13, 0.95, 1.0), spread=rng.uniform(0.15, 0.3),
                wing=brown, tail=white, leg=hsv(0.13, 0.9, 0.95), neck=0.05, leg_len=0.28)
    return bird(rng, spec), [spec["spread"], brown[2], white[2]]


def elephant(rng: random.Random):
    fur = rng.choice([hsv(0.6, 0.08, 0.6), hsv(0.58, 0.15, 0.5), hsv(0.6, 0.05, 0.72)])
    spec = dict(body=(0.5, 0.36, 0.3), leg=(0.32, 0.12), fur=fur, head=0.26, neck=0.0, snout=(0.0, 0.0), ears="none", tail="short", trunk=True, hooves=True, hoof=hsv(0.1, 0.1, 0.8))
    parts = [quadruped(rng, spec)]
    hx, hy = 0.5 * 0.85 + 0.26 * 0.4, 0.32 + 0.36 * 0.85 + 0.36 * 0.35
    for z in (-1, 1):
        parts.append(ellipsoid((0.04, 0.3, 0.26), fur, (hx - 0.04, hy, z * 0.3), (0, z * 18, 0)))
        parts.append(limb([(hx + 0.2, hy - 0.2, z * 0.1), (hx + 0.42, hy - 0.3, z * 0.12)], 0.03, hsv(0.12, 0.1, 0.97), 8))
    return merge(parts), [fur[0], fur[1], fur[2]]


def envelope(rng: random.Random):
    paper, seal = hsv(rng.uniform(0.08, 0.14), rng.uniform(0.02, 0.25), rng.uniform(0.9, 1.0)), hsv(rng.choice([0.0, 0.98, 0.6]), 0.85, 0.8)
    parts = [box((1.0, 0.65, 0.07), paper, roundness=0.05),
             place(disc(0.52, 0.075, hsv(0.1, 0.1, 0.8), segments=3), (0, 0.18, 0.005), (90, 0, 0), (0.92, 1.0, 0.52)),
             place(disc(0.5, 0.082, paper, segments=3), (0, 0.17, 0.012), (90, 0, 0), (0.9, 1.0, 0.5)), disc(0.07, 0.09, seal, (0, 0.0, 0.07), (90, 0, 0)),
             box((0.16, 0.2, 0.09), hsv(rng.random(), 0.6, 0.95), (0.34, -0.16, 0.0), roundness=0.1)]
    return merge(parts), [paper[0], seal[0], paper[2]]


def fan(rng: random.Random):
    c, blade_c = hsv(rng.random(), 0.6, 0.85), hsv(rng.choice([0.55, 0.0, 0.3]), 0.3, 0.9)
    parts = [disc(0.3, 0.06, c, (0, 0.03, 0)), limb([(0, 0.05, 0), (0, 0.75, 0)], 0.04, hsv(0, 0, 0.7), 10), ellipsoid((0.16, 0.15, 0.16), c, (0, 0.92, -0.1))]
    for k in range(3):
        parts.append(place(ellipsoid((0.3, 0.07, 0.015), blade_c, (0.25, 0, 0)), (0, 0.92, 0.0), (0, 0, k * 120 + 10)))
    a = np.linspace(0, 2 * np.pi, 33)
    parts.append(limb(np.stack([0.42 * np.cos(a), 0.92 + 0.42 * np.sin(a), np.full_like(a, 0.05)], 1), 0.012, hsv(0, 0, 0.55), 6))
    for k in range(6):
        t = k * math.pi / 6
        parts.append(limb([(0.42 * math.cos(t), 0.92 + 0.42 * math.sin(t), 0.05), (-0.42 * math.cos(t), 0.92 - 0.42 * math.sin(t), 0.05)], 0.006, hsv(0, 0, 0.55), 6))
    return merge(parts), [c[0], blade_c[0]]


def fish(rng: random.Random):
    c, c2 = hsv(rng.random(), rng.uniform(0.6, 0.95), 0.95), hsv(rng.random(), 0.7, 1.0)
    length, height = rng.uniform(0.9, 1.1), rng.uniform(0.35, 0.5)
    body = ellipsoid((length / 2, height / 2, 0.14), c, sharp=0.9)
    stripes(body, c, c2, rng.choice([2, 3, 4]), axis=0, phase=rng.uniform(0, 3), width=0.3)
    parts = [body, place(disc(height * 0.7, 0.04, c2, segments=3), (-length * 0.62, 0, 0), (90, 0, 90)), place(disc(0.18, 0.03, c2, segments=3), (0.0, height * 0.55, 0), (90, 0, 90)),
             ball(0.05, (1, 1, 1, 1), (length * 0.3, 0.06, 0.12), 8), ball(0.026, (0.02, 0.02, 0.04, 1), (length * 0.33, 0.06, 0.15), 8)]
    for z in (-1, 1):
        parts.append(ellipsoid((0.1, 0.03, 0.06), c2, (0.05, -0.1, z * 0.15), (z * 20, 0, -20)))
    return merge(parts), [length, height, c[0], c2[0]]


def goat(rng: random.Random):
    fur = rng.choice([hsv(0.1, 0.05, 0.95), hsv(0.08, 0.4, 0.55), hsv(0.07, 0.15, 0.3), hsv(0.09, 0.3, 0.8)])
    spec = dict(body=(0.42, 0.24, 0.19), leg=(0.3, 0.05), fur=fur, head=0.15, head_stretch=1.3, neck=0.18, neck_angle=50, neck_r=0.1, snout=(0.08, 0.06), ears="floppy", ear_size=0.13,
                tail="short", hooves=True)
    parts = [quadruped(rng, spec)]
    hx = 0.42 * 0.85 + 0.18 * math.cos(math.radians(50)) + 0.15 * 0.4
    hy = 0.3 + 0.24 * 0.85 + 0.24 * 0.35 + 0.18 * math.sin(math.radians(50))
    for z in (-1, 1):
        parts.append(limb([(hx - 0.02, hy + 0.12, z * 0.05), (hx - 0.12, hy + 0.3, z * 0.08), (hx - 0.28, hy + 0.34, z * 0.1)], lambda u: 0.035 * (1 - 0.7 * u), hsv(0.12, 0.2, 0.85), 8))
    parts.append(cone(0.04, 0.16, hsv(0.1, 0.05, 0.95), (hx + 0.12, hy - 0.22, 0), (0, 0, 180)))
    return merge(parts), [fur[0], fur[2], 1.0]


def guitar(rng: random.Random):
    wood, dark = hsv(rng.uniform(0.07, 0.1), rng.uniform(0.6, 0.8), rng.uniform(0.55, 0.85)), hsv(0.07, 0.5, 0.15)
    parts = [disc(0.34, 0.14, wood, (0, -0.2, 0), (90, 0, 0), 36), disc(0.26, 0.14, wood, (0, 0.14, 0), (90, 0, 0), 36), disc(0.1, 0.16, dark, (0, -0.15, 0), (90, 0, 0), 24),
             box((0.12, 0.95, 0.08), hsv(0.07, 0.6, 0.25), (0, 0.78, -0.02), roundness=0.1), box((0.17, 0.22, 0.08), wood, (0, 1.32, -0.02), roundness=0.2)]
    for k in range(6):
        x = -0.04 + k * 0.016
        parts.append(limb([(x, -0.32, 0.075), (x, 1.2, 0.045)], 0.004, hsv(0, 0, 0.88), 4))
    for k in range(3):
        for z in (-1, 1):
            parts.append(ball(0.018, hsv(0, 0, 0.8), (z * 0.1, 1.24 + k * 0.06, -0.02), 6))
    return merge(parts), [wood[0], wood[2]]


def house(rng: random.Random):
    wall, roof, door = hsv(rng.random(), rng.uniform(0.15, 0.5), rng.uniform(0.85, 1.0)), hsv(rng.choice([0.0, 0.05, 0.08, 0.6]), 0.7, 0.6), hsv(rng.random(), 0.7, 0.55)
    w = rng.uniform(0.9, 1.1)
    parts = [box((w, 0.62, 0.7), wall, (0, 0.31, 0), roundness=0.05), box((w * 0.62, 0.06, 0.82), roof, (-w * 0.2, 0.84, 0), (0, 0, 32), roundness=0.1), box((w * 0.62, 0.06, 0.82), roof, (w * 0.2, 0.84, 0), (0, 0, -32), roundness=0.1),
             box((0.2, 0.36, 0.03), door, (0.0, 0.18, 0.36), roundness=0.1), box((0.14, 0.3, 0.14), hsv(0.05, 0.5, 0.5), (w * 0.28, 1.0, -0.1), roundness=0.05)]
    for sx in (-1, 1):
        parts.append(box((0.18, 0.18, 0.03), hsv(0.58, 0.35, 0.95), (sx * w * 0.32, 0.4, 0.36), roundness=0.1))
    parts.append(ball(0.016, hsv(0.13, 0.9, 1.0), (0.06, 0.18, 0.385), 6))
    return merge(parts), [w, wall[0], roof[0]]


def gift(rng: random.Random):
    c, rib = hsv(rng.random(), rng.uniform(0.6, 0.95), rng.uniform(0.75, 1.0)), hsv(rng.random(), 0.7, 1.0)
    size = rng.uniform(0.7, 0.9)
    parts = [box((size, size * 0.8, size), c, (0, size * 0.4, 0), roundness=0.08), box((size * 1.04, size * 0.12, size * 1.04), c, (0, size * 0.84, 0), roundness=0.1),
             box((size * 0.16, size * 0.8, size * 1.02), rib, (0, size * 0.4, 0), roundness=0.05), box((size * 1.02, size * 0.8, size * 0.16), rib, (0, size * 0.4, 0), roundness=0.05),
             box((size * 0.17, size * 0.13, size * 1.06), rib, (0, size * 0.85, 0)), box((size * 1.06, size * 0.13, size * 0.17), rib, (0, size * 0.85, 0))]
    ang = np.linspace(0, 2 * np.pi, 25)
    for z in (-1, 1):
        loop = np.stack([0.14 * np.cos(ang), size * 0.95 + 0.12 * np.sin(ang), np.zeros_like(ang)], 1)
        parts.append(place(limb(loop, 0.03, rib, 8), (z * 0.14, 0, 0), (0, 25 * z, 0)))
    parts.append(ball(0.06, rib, (0, size * 0.93, 0), 8))
    return merge(parts), [c[0], rib[0], size]


def helicopter(rng: random.Random):
    c, glass = hsv(rng.random(), 0.8, 0.85), hsv(0.58, 0.45, 0.45)
    parts = [ellipsoid((0.45, 0.3, 0.27), c, (0, 0.55, 0)), ellipsoid((0.26, 0.2, 0.24), glass, (0.28, 0.6, 0)),
             limb([(-0.35, 0.58, 0), (-0.8, 0.62, 0), (-1.1, 0.78, 0)], lambda u: 0.07 * (1 - 0.55 * u), c, 8), limb([(0, 0.82, 0), (0, 0.95, 0)], 0.04, hsv(0, 0, 0.3), 6)]
    for k in range(4):
        parts.append(place(ellipsoid((0.62, 0.012, 0.045), hsv(0, 0, 0.12), (0.62, 0, 0)), (0, 0.96, 0), (0, k * 90 + 20, 0)))
    parts.append(place(ellipsoid((0.2, 0.012, 0.03), hsv(0, 0, 0.12), (0.2, 0, 0)), (-1.1, 0.78, 0.07), (90, 0, 0)))
    for z in (-0.22, 0.22):
        parts.append(limb([(0.4, 0.2, z), (-0.4, 0.2, z)], 0.02, hsv(0, 0, 0.25), 6))
        for x in (0.2, -0.2):
            parts.append(limb([(x, 0.2, z), (x * 0.9, 0.38, z * 0.7)], 0.015, hsv(0, 0, 0.25), 6))
    return merge(parts), [c[0], c[1]]


GENERATORS.update({"bus": bus, "candle": candle, "cat": cat, "eagle": eagle, "elephant": elephant, "envelope": envelope, "fan": fan, "fish": fish, "goat": goat,
                   "guitar": guitar, "house": house, "gift": gift, "helicopter": helicopter})
