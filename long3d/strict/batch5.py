"""Batch 5 (most-used words of the planner first): rose, snail, uniform, van, windmill, xenops, zinnia, jacket, jam, juice, kettle, key."""
from __future__ import annotations

import math
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import merge
from .batch2 import bird
from .identity import NamedParts
from .kits import ball, box, cone, disc, ellipsoid, hsv, limb, place, wheel
from .objects import GENERATORS


def rose(rng: random.Random):
    # c holds (hue, saturation, value), NOT an RGB colour: it was passed back into hsv() below, which turned red roses grey.
    c = (rng.choice([0.0, 0.985, 0.01, 0.96]), rng.uniform(0.8, 1.0), rng.uniform(0.8, 1.0))
    green = hsv(0.3, 0.7, 0.45)
    head_y = 0.95
    parts = [limb([(0, 0, 0), (rng.uniform(-0.05, 0.05), head_y / 2, 0), (0, head_y - 0.1, 0)], 0.032, green, 8)]
    parts.append(ball(0.12, hsv(c[0], c[1], c[2] * 0.7), (0, head_y, 0), 10))
    for ring, (radius, count, lift) in enumerate([(0.14, 5, 0.06), (0.22, 6, 0.0), (0.3, 7, -0.06)]):
        for k in range(count):
            a = 2 * math.pi * (k + 0.5 * ring) / count
            parts.append(place(ellipsoid((0.11 + 0.03 * ring, 0.15, 0.05), hsv(c[0], c[1], c[2] * (1 - 0.08 * ring)), (0, 0, radius)), (0, head_y + lift, 0), (0, math.degrees(a), 18 * ring)))
    for sx in (-1, 1):
        parts.append(ellipsoid((0.2, 0.05, 0.1), green, (sx * 0.17, 0.4 + 0.06 * sx, 0), (0, 0, sx * 30)))
        parts.append(cone(0.025, 0.07, green, (sx * 0.04, 0.2 + 0.1 * sx, 0.03), (0, 0, sx * 70)))
    for k in range(5):
        parts.append(place(ellipsoid((0.07, 0.015, 0.04), green, (0, 0, 0.14)), (0, head_y - 0.12, 0), (0, 72 * k, -30)))
    return merge(parts), [c[0], c[1]]


def snail(rng: random.Random):
    shell, body = hsv(rng.uniform(0.04, 0.12), rng.uniform(0.5, 0.8), rng.uniform(0.6, 0.9)), hsv(rng.uniform(0.1, 0.18), rng.uniform(0.2, 0.45), rng.uniform(0.7, 0.9))
    turns = rng.uniform(2.2, 3.0)
    t = np.linspace(0, 1, 60)
    ang = t * turns * 2 * math.pi
    radius = 0.08 + 0.34 * t
    path = np.stack([-0.1 + radius * np.cos(ang) * 0.9, 0.5 + radius * np.sin(ang), 0.0 * t], 1)
    spiral = P.tube(path[::-1], lambda u: 0.035 + 0.1 * (1 - u), 12).colored(shell)
    parts = [spiral, ellipsoid((0.75, 0.13, 0.17), body, (0.1, 0.13, 0), sharp=0.9), ellipsoid((0.18, 0.15, 0.17), body, (0.72, 0.2, 0))]
    for sz in (-1, 1):
        parts.append(limb([(0.78, 0.3, sz * 0.06), (0.86, 0.55, sz * 0.1)], 0.018, body, 6))
        parts.append(ball(0.04, (0.05, 0.05, 0.08, 1), (0.87, 0.57, sz * 0.1), 8))
    return merge(parts), [turns / 3, shell[0], body[0]]


def uniform(rng: random.Random):
    shirt, accent, tie = hsv(rng.uniform(0.5, 0.62), rng.uniform(0.1, 0.4), rng.uniform(0.85, 1.0)), hsv(rng.choice([0.6, 0.0, 0.33, 0.08]), 0.8, 0.5), hsv(rng.choice([0.0, 0.6, 0.1]), 0.9, 0.7)
    parts = [box((0.8, 0.9, 0.3), shirt, (0, 0.45, 0), roundness=0.35)]
    for sx in (-1, 1):
        parts.append(limb([(sx * 0.4, 0.8, 0), (sx * 0.62, 0.55, 0.02), (sx * 0.68, 0.22, 0.04)], 0.11, shirt, 10))
        parts.append(place(ellipsoid((0.13, 0.04, 0.1), shirt, (0, 0, 0)), (sx * 0.2, 0.9, 0.1), (0, 0, sx * 35)))
        parts.append(ball(0.075, hsv(0.07, 0.4, 0.9), (sx * 0.69, 0.14, 0.04), 8))
    parts.append(place(disc(0.17, 0.35, tie, segments=3), (0, 0.5, 0.17), (90, 0, 0), (0.55, 1.0, 1.0)))
    parts.append(box((0.14, 0.07, 0.07), tie, (0, 0.8, 0.16), roundness=0.4))
    for k in range(4):
        parts.append(ball(0.025, accent, (0, 0.76 - k * 0.14, 0.16), 6))
    parts.append(box((0.82, 0.12, 0.32), accent, (0, 0.06, 0), roundness=0.3))
    return merge(parts), [shirt[0], accent[0], tie[0]]


def van(rng: random.Random):
    c = hsv(rng.random(), rng.uniform(0.0, 0.8), rng.uniform(0.75, 0.98))
    glass = hsv(0.58, 0.4, 0.4)
    length = rng.uniform(1.25, 1.45)
    parts: NamedParts = [("chassis", box((length, 0.34, 0.62), c, (0, 0.3, 0), roundness=0.3)), ("cabin", box((length * 0.8, 0.42, 0.6), c, (-length * 0.08, 0.66, 0), roundness=0.35)),
                         ("window", box((length * 0.22, 0.2, 0.62), glass, (length * 0.22, 0.7, 0), roundness=0.3)), ("window", box((0.02, 0.2, 0.5), glass, (length * 0.33, 0.7, 0), roundness=0.2))]
    for sx in (-0.32, 0.32):
        for sz in (-0.31, 0.31):
            parts.append(("tyre", wheel(0.13, 0.12, hsv(0, 0, 0.08), hsv(0, 0, 0.75), (sx * length, 0.0, sz))))
    for sz in (-0.2, 0.2):
        parts.append(("light", ball(0.05, hsv(0.15, 0.5, 1.0), (length / 2, 0.34, sz), 8)))
    from .kits import place as _place
    rotated = [(n, _place(m, rotation=(0, -90, 0))) for n, m in parts]
    return merge([m for _n, m in rotated]), [length, c[0], c[1]], rotated


def windmill(rng: random.Random):
    wall, roof, blade = hsv(rng.uniform(0.05, 0.12), rng.uniform(0.1, 0.4), rng.uniform(0.8, 0.95)), hsv(rng.choice([0.0, 0.08, 0.6]), 0.7, 0.6), hsv(0.1, 0.2, 0.95)
    t = np.linspace(0, 1, 12)
    profile = np.stack([0.42 - 0.2 * t, t * 1.0], 1)
    profile[0, 0] = 0.0
    tower = P.lathe(np.vstack([[0, 0], profile[1:], [0, 1.0]]), 28, False).colored(wall)
    parts: NamedParts = [("body", tower), ("roof", cone(0.28, 0.3, roof, (0, 1.0, 0)))]
    for k in range(4):
        a = 90 * k + rng.uniform(0, 20)
        parts.append(("blade", place(merge([box((0.04, 0.8, 0.02), hsv(0.08, 0.5, 0.35), (0, 0.4, 0)), box((0.2, 0.55, 0.015), blade, (0.1, 0.5, 0.01), roundness=0.05)]), (0, 1.05, 0.28), (0, 0, a))))
    parts.append(("door", box((0.16, 0.26, 0.04), hsv(0.07, 0.6, 0.35), (0, 0.13, 0.42), roundness=0.2)))
    parts.append(("window", ball(0.06, hsv(0.58, 0.3, 0.9), (0, 0.55, 0.3), 8)))
    return merge([m for _n, m in parts]), [wall[0], roof[0]], parts


def xenops(rng: random.Random):
    brown, belly, bill = hsv(rng.uniform(0.05, 0.1), rng.uniform(0.4, 0.65), rng.uniform(0.35, 0.55)), hsv(0.09, rng.uniform(0.2, 0.4), rng.uniform(0.7, 0.9)), hsv(0.1, 0.3, rng.uniform(0.65, 0.85))
    spec = dict(size=(rng.uniform(0.27, 0.33), rng.uniform(0.18, 0.22), rng.uniform(0.15, 0.19)), body=brown, belly=belly, head=0.11, beak=bill, wing=hsv(0.06, 0.6, 0.32), tail=hsv(0.03, 0.7, 0.4), leg=hsv(0.09, 0.2, 0.55), neck=0.0, leg_len=0.26, tilt=10)
    return bird(rng, spec), [brown[2], belly[2]]


def zinnia(rng: random.Random):
    hue = rng.choice([0.0, 0.05, 0.12, 0.9, 0.95, 0.8])
    c, centre, green = hsv(hue, rng.uniform(0.6, 0.95), 1.0), hsv(0.13, 0.9, 0.85), hsv(0.3, 0.7, 0.45)
    head_y = 0.95
    parts = [limb([(0, 0, 0), (0.03, head_y / 2, 0), (0, head_y - 0.05, 0)], 0.035, green, 8), ball(0.1, centre, (0, head_y + 0.03, 0.03), 10)]
    for ring in range(4):
        count = 12 + 4 * ring
        for k in range(count):
            a = 360 * (k + 0.5 * ring) / count
            parts.append(place(ellipsoid((0.15 + 0.03 * ring, 0.06, 0.025), hsv(hue + 0.015 * ring, 0.85 - 0.1 * ring, 1.0), (0.16 + 0.06 * ring, 0, 0.0)), (0, head_y - 0.01 * ring, 0), (0, 0, a)))
    for sx in (-1, 1):
        parts.append(ellipsoid((0.22, 0.06, 0.02), green, (sx * 0.2, 0.4 + 0.05 * sx, 0), (0, 0, sx * 28)))
    return merge(parts), [hue, c[1]]


def jacket(rng: random.Random):
    c, trim = hsv(rng.random(), rng.uniform(0.5, 0.95), rng.uniform(0.6, 0.95)), hsv(0.0, 0.0, rng.uniform(0.15, 0.95))
    parts = [box((0.86, 0.95, 0.32), c, (0, 0.47, 0), roundness=0.35), box((0.04, 0.95, 0.34), trim, (0, 0.47, 0.01), roundness=0.1), box((0.5, 0.12, 0.3), c, (0, 0.96, -0.02), roundness=0.5)]
    for sx in (-1, 1):
        parts.append(limb([(sx * 0.43, 0.82, 0), (sx * 0.62, 0.55, 0.03), (sx * 0.7, 0.2, 0.06)], 0.12, c, 10))
        parts.append(disc(0.1, 0.09, trim, (sx * 0.71, 0.14, 0.06), (0, 0, 90)))
        parts.append(box((0.18, 0.16, 0.04), trim, (sx * 0.26, 0.3, 0.17), roundness=0.2))
    parts.append(box((0.88, 0.09, 0.34), trim, (0, 0.03, 0.0), roundness=0.3))
    parts.append(box((0.05, 0.07, 0.04), hsv(0.12, 0.2, 0.9), (0.0, 0.75, 0.17)))
    return merge(parts), [c[0], c[1], trim[2]]


def jam(rng: random.Random):
    fruit, lid = hsv(rng.choice([0.97, 0.0, 0.8, 0.08, 0.12]), rng.uniform(0.7, 1.0), rng.uniform(0.4, 0.7)), hsv(rng.random(), 0.6, 0.9)
    glass = hsv(0.5, 0.15, 0.97)
    parts = [disc(0.34, 0.62, glass, (0, 0.31, 0), segments=32), disc(0.3, 0.52, fruit, (0, 0.28, 0), segments=32), disc(0.37, 0.12, hsv(0.0, 0.0, 0.8), (0, 0.67, 0), segments=32),
             disc(0.4, 0.09, lid, (0, 0.77, 0), segments=32), disc(0.37, 0.28, hsv(0.12, 0.1, 0.97), (0, 0.32, 0.0), segments=32)]
    parts[-1] = place(box((0.5, 0.32, 0.015), hsv(0.12, 0.1, 0.97), (0, 0, 0)), (0, 0.32, 0.345))
    parts.append(ball(0.07, fruit, (0, 0.32, 0.36), 8))
    return merge(parts), [fruit[0], lid[0]]


def juice(rng: random.Random):
    fruit = hsv(rng.choice([0.08, 0.13, 0.0, 0.33, 0.97]), rng.uniform(0.7, 1.0), 1.0)
    glass = hsv(0.5, 0.1, 0.97)
    t = np.linspace(0, 1, 10)
    profile = np.stack([0.0 + 0.0 * t, 0 * t], 1)
    outer = np.array([[0.0, 0.0], [0.24, 0.0], [0.27, 0.05], [0.32, 0.8], [0.0, 0.8]])
    inner = np.array([[0.0, 0.05], [0.22, 0.05], [0.29, 0.66], [0.0, 0.66]])
    parts = [P.lathe(outer, 32, False).colored(glass), P.lathe(inner, 32, False).colored(fruit)]
    parts.append(limb([(0.06, 0.4, 0.04), (0.1, 0.9, 0.04), (0.2, 1.1, 0.04)], 0.022, hsv(rng.random(), 0.8, 1.0), 6))
    parts.append(place(disc(0.22, 0.05, hsv(fruit[0], 0.7, 1.0), segments=24), (0.3, 0.76, 0.0), (0, 0, 90)))
    parts.append(ball(0.04, hsv(0.3, 0.8, 0.5), (0.32, 0.82, 0.02), 6))
    return merge(parts), [fruit[0], 0.5]


def kettle(rng: random.Random):
    c = rng.choice([hsv(0.0, 0.85, 0.85), hsv(0.58, 0.6, 0.8), hsv(0.0, 0.0, 0.8), hsv(0.33, 0.55, 0.65), hsv(0.12, 0.85, 0.95)])
    metal = hsv(0.0, 0.0, 0.2)
    profile = np.array([[0.0, 0.0], [0.42, 0.0], [0.5, 0.18], [0.46, 0.5], [0.28, 0.66], [0.0, 0.68]])
    parts = [P.lathe(profile, 36, False).colored(c), disc(0.12, 0.08, c, (0, 0.7, 0)), ball(0.06, metal, (0, 0.78, 0), 8)]
    parts.append(limb([(0.4, 0.15, 0), (0.62, 0.28, 0), (0.78, 0.55, 0), (0.7, 0.62, 0)], lambda u: 0.07 * (1 - 0.5 * u), c, 10))
    a = np.linspace(0.2, 2.9, 20)
    parts.append(limb(np.stack([-0.52 * np.cos(a) * 0.0 - 0.5 + 0.0 * a, 0.35 + 0.34 * np.sin(a), 0.0 * a], 1) + np.stack([0.18 * np.cos(a), 0.0 * a, 0.0 * a], 1), 0.035, metal, 8))
    return merge(parts), [c[0], c[1]]


def key(rng: random.Random):
    metal = hsv(rng.uniform(0.1, 0.15), rng.uniform(0.0, 0.7), rng.uniform(0.8, 1.0))
    ang = np.linspace(0, 2 * np.pi, 31)
    bow = limb(np.stack([0.26 * np.cos(ang), 0.26 * np.sin(ang), 0 * ang], 1), 0.07, metal, 10)
    parts = [bow, box((0.1, 0.95, 0.09), metal, (0, -0.72, 0), roundness=0.3)]
    for k in range(rng.randint(2, 4)):
        parts.append(box((0.16, 0.09, 0.08), metal, (0.1, -0.95 - 0.0 + k * 0.13, 0), roundness=0.2))
    parts.append(ball(0.05, hsv(0.0, 0.0, 0.25), (0, 0, 0.06), 8))
    return merge(parts), [metal[0], metal[1]]


GENERATORS.update({"rose": rose, "snail": snail, "uniform": uniform, "van": van, "windmill": windmill, "xenops": xenops, "zinnia": zinnia, "jacket": jacket, "jam": jam, "juice": juice,
                   "kettle": kettle, "key": key})
