"""Batch 3 of the object generators: ink, iron, igloo, iguana, jeep, kite, motorcycle, necklace, net, onion, pencil, quill."""
from __future__ import annotations

import math
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import merge
from .kits import ball, box, cone, disc, ellipsoid, hsv, limb, place, shade_by_height, stripes, wheel
from .objects import GENERATORS


def ink(rng: random.Random):
    glass, ink_c = hsv(rng.uniform(0.45, 0.55), rng.uniform(0.1, 0.3), 0.95), hsv(rng.random(), rng.uniform(0.7, 1.0), rng.uniform(0.25, 0.5))
    parts = [disc(0.38, 0.5, glass, (0, 0.25, 0), segments=32), disc(0.2, 0.18, glass, (0, 0.58, 0), segments=24), disc(0.22, 0.14, hsv(0.0, 0.0, 0.15), (0, 0.72, 0), segments=24),
             disc(0.33, 0.34, ink_c, (0, 0.2, 0), segments=28), ellipsoid((0.04, 0.07, 0.04), ink_c, (0.5, 0.07, 0.1))]
    parts.append(place(limb([(0, 0, 0), (0.12, 0.35, 0), (0.22, 0.75, 0), (0.28, 0.98, 0)], lambda u: 0.02 + 0.035 * (1 - u), hsv(0.6, 0.1, 0.98), 8), (0.15, 0.7, 0), (0, 0, -25)))
    return merge(parts), [ink_c[0], 0.5]


def iron(rng: random.Random):
    c = hsv(rng.random(), rng.uniform(0.0, 0.7), rng.uniform(0.7, 0.95))
    plate = hsv(0.0, 0.0, rng.uniform(0.7, 0.9))
    parts = [ellipsoid((0.55, 0.07, 0.3), plate, (0, 0.07, 0), sharp=0.55), ellipsoid((0.45, 0.2, 0.26), c, (-0.03, 0.26, 0), sharp=0.7)]
    ang = np.linspace(0, np.pi, 13)
    arch = np.stack([-0.08 + 0.22 * np.cos(ang), 0.44 + 0.2 * np.sin(ang), np.zeros_like(ang)], 1)
    parts.append(limb(arch, 0.05, hsv(0.0, 0.0, 0.15), 10))
    parts.append(disc(0.05, 0.05, hsv(0.0, 0.8, 0.8), (0.3, 0.46, 0.0)))
    for k in range(5):
        parts.append(ball(0.016, hsv(0, 0, 0.45), (-0.4 + k * 0.05, 0.14, 0.27 - abs(k - 2) * 0.01), 6))
    return merge(parts), [c[0], c[1]]


def igloo(rng: random.Random):
    snow = hsv(0.58, rng.uniform(0.0, 0.12), 0.98)
    dome = ellipsoid((0.62, 0.66, 0.62), snow, (0, 0.0, 0), sharp=0.95, detail=18)
    keep = dome.pos[:, 1] >= -0.02
    flat = dome.pos.copy()
    flat[:, 1] = np.maximum(flat[:, 1], 0.0)   # only the upper half is a dome; the lower half is flattened onto the ground
    from ..g3d.mesh import Mesh, smooth_normals
    dome = Mesh(flat, dome.idx, None, None)
    dome.nrm = smooth_normals(dome.pos, dome.idx)
    dome.colored(snow)
    stripes(dome, snow, hsv(0.58, 0.18, 0.82), rng.choice([5, 6, 7]), axis=1, phase=1.2, width=0.06)
    parts = [dome, disc(0.64, 0.04, hsv(0.58, 0.12, 0.9), (0, -0.01, 0), segments=36)]
    parts.append(place(ellipsoid((0.28, 0.22, 0.26), snow, (0, 0.0, 0)), (0.55, 0.12, 0)))
    parts.append(place(ellipsoid((0.12, 0.17, 0.2), hsv(0.62, 0.5, 0.2), (0, 0, 0)), (0.76, 0.12, 0)))
    for _ in range(rng.randint(3, 6)):
        a, r = rng.uniform(-3, 3), 0.85
        parts.append(ball(rng.uniform(0.04, 0.08), hsv(0.55, 0.05, 1.0), (r * math.cos(a), 0.03, r * math.sin(a)), 8))
    return merge(parts), [snow[1], float(keep.mean())]


def iguana(rng: random.Random):
    c, belly = hsv(rng.uniform(0.22, 0.3), rng.uniform(0.55, 0.8), rng.uniform(0.5, 0.8)), hsv(0.18, 0.3, 0.9)
    body = ellipsoid((0.4, 0.14, 0.15), c, (0, 0.28, 0))
    spots = rng.choice([4, 5, 6])
    stripes(body, c, hsv(0.2, 0.7, 0.35), spots, axis=0, phase=rng.uniform(0, 3), width=0.25)
    parts = [body, ellipsoid((0.2, 0.12, 0.13), c, (0.5, 0.34, 0), (0, 0, 15)), ellipsoid((0.3, 0.04, 0.12), belly, (0.02, 0.2, 0)),
             limb([(-0.38, 0.28, 0), (-0.6, 0.24, 0.06), (-0.82, 0.12, -0.05), (-0.98, 0.05, 0.04)], lambda u: 0.1 * (1 - 0.85 * u), c, 10)]
    for z in (-1, 1):
        parts.append(ball(0.035, (1, 0.9, 0.2, 1), (0.6, 0.4, z * 0.1), 8))
        parts.append(ball(0.017, (0, 0, 0, 1), (0.63, 0.4, z * 0.115), 6))
        for x in (0.28, -0.25):
            parts.append(limb([(x, 0.22, z * 0.1), (x + 0.04, 0.16, z * 0.26), (x + 0.12, 0.03, z * 0.3)], 0.04, c, 8))
    for k in range(9):
        parts.append(cone(0.03, 0.1 - k * 0.006, hsv(0.2, 0.7, 0.5), (0.35 - k * 0.1, 0.4 - k * 0.012, 0)))
    parts.append(ellipsoid((0.04, 0.09, 0.03), belly, (0.52, 0.2, 0)))
    return place(merge(parts), rotation=(0, -90, 0)), [c[0], c[1], spots / 6]


def jeep(rng: random.Random):
    c, dark = rng.choice([hsv(0.25, 0.5, 0.45), hsv(0.08, 0.9, 0.95), hsv(0.58, 0.6, 0.6), hsv(0.0, 0.7, 0.75)]), hsv(0, 0, 0.12)
    length = rng.uniform(1.05, 1.25)
    parts = [box((length, 0.34, 0.62), c, (0, 0.38, 0), roundness=0.2), box((0.12, 0.34, 0.66), c, (length * 0.25, 0.7, 0), roundness=0.2), box((0.5, 0.04, 0.6), hsv(0.58, 0.4, 0.35), (length * 0.25, 0.72, 0)),
             box((0.04, 0.3, 0.6), hsv(0.58, 0.45, 0.4), (length * 0.34, 0.66, 0), (0, 0, -20))]
    for sx in (-0.34, 0.34):
        for sz in (-0.34, 0.34):
            parts.append(wheel(0.2, 0.15, dark, hsv(0, 0, 0.7), (sx * length, 0.2, sz)))
    parts.append(wheel(0.18, 0.1, dark, hsv(0, 0, 0.7), (-length / 2 - 0.1, 0.45, 0.0)))
    for z in (-0.22, 0.22):
        parts.append(ball(0.06, hsv(0.15, 0.5, 1.0), (length / 2, 0.42, z), 8))
    a = np.linspace(0, np.pi, 11)
    parts.append(limb(np.stack([-0.1 + 0 * a, 0.55 + 0.35 * np.sin(a), -0.28 + 0.56 * a / np.pi], 1), 0.025, dark, 6))
    return merge(parts), [length, c[0], c[1]]


def kite(rng: random.Random):
    c1, c2 = hsv(rng.random(), 0.85, 1.0), hsv(rng.random(), 0.85, 1.0)
    body = place(disc(0.5, 0.03, c1, segments=4), (0, 0.6, 0), (90, 0, 0), (1.0, 1.0, 1.45))
    parts = [body, place(disc(0.3, 0.035, c2, segments=4), (0.0, 0.6, 0.01), (90, 0, 0), (0.7, 1.0, 1.0)), limb([(0, 0.0, 0.02), (0, 1.35, 0.02)], 0.012, hsv(0.1, 0.5, 0.6), 6),
             limb([(-0.52, 0.6, 0.02), (0.52, 0.6, 0.02)], 0.012, hsv(0.1, 0.5, 0.6), 6)]
    t = np.linspace(0, 1, 18)
    path = np.stack([0.12 * np.sin(t * 9), -t * 0.9, np.full_like(t, 0.02)], 1)
    parts.append(limb(path, 0.012, hsv(0.0, 0.0, 0.3), 6))
    for k in range(1, 5):
        i = int(k * 3.4)
        parts.append(place(disc(0.07, 0.02, hsv(rng.random(), 0.9, 1.0), segments=4), (path[i][0], path[i][1], 0.02), (90, 0, 20), (1.0, 1.0, 1.3)))
    return merge(parts), [c1[0], c2[0]]


def motorcycle(rng: random.Random):
    c = rng.choice([hsv(0.0, 0.85, 0.8), hsv(0.58, 0.8, 0.75), hsv(0.1, 0.9, 0.95), hsv(0.0, 0.0, 0.15)])
    dark, metal = hsv(0, 0, 0.1), hsv(0, 0, 0.78)
    ang = np.linspace(0, 2 * np.pi, 37)
    parts = []
    for x in (-0.5, 0.5):
        parts.append(limb(np.stack([x + 0.3 * np.cos(ang), 0.3 + 0.3 * np.sin(ang), np.zeros_like(ang)], 1), 0.05, dark, 10))
        parts.append(disc(0.08, 0.06, metal, (x, 0.3, 0), (90, 0, 0)))
        parts.append(disc(0.26, 0.04, hsv(0, 0, 0.55), (x, 0.3, 0), (90, 0, 0)))
    parts += [ellipsoid((0.2, 0.12, 0.12), c, (0.12, 0.62, 0)), box((0.34, 0.07, 0.14), hsv(0, 0, 0.12), (-0.2, 0.6, 0), roundness=0.4), limb([(0.5, 0.3, 0), (0.38, 0.62, 0), (0.34, 0.92, 0)], 0.03, metal, 8),
              limb([(0.34, 0.92, -0.2), (0.34, 0.92, 0.2)], 0.025, dark, 8), limb([(-0.5, 0.3, 0), (-0.25, 0.42, 0), (0.0, 0.42, 0), (0.2, 0.45, 0)], 0.04, c, 8),
              ellipsoid((0.2, 0.07, 0.06), metal, (-0.18, 0.3, 0.12), (0, 0, 8)), ball(0.07, hsv(0.15, 0.4, 1.0), (0.46, 0.84, 0), 8), disc(0.09, 0.05, hsv(0.0, 0.0, 0.6), (0.0, 0.4, 0.0), (90, 0, 0))]
    return merge(parts), [c[0], c[1], c[2]]


def necklace(rng: random.Random):
    count = rng.randint(14, 22)
    palette = [hsv(rng.random(), rng.uniform(0.5, 0.95), 1.0) for _ in range(rng.randint(2, 4))]
    parts = []
    for k in range(count):
        t = k / (count - 1)
        a = math.pi * (1.1 + 0.8 * (1 - 2 * abs(t - 0.5)) * 0) + (t - 0.5) * math.pi * 1.5
        x, y = 0.62 * math.sin((t - 0.5) * math.pi * 1.7), -0.55 * math.cos((t - 0.5) * math.pi * 1.7) + 0.6
        parts.append(ball(0.06 + 0.012 * math.sin(k), palette[k % len(palette)], (x, y, 0), 10))
    parts.append(ellipsoid((0.08, 0.12, 0.05), hsv(rng.random(), 0.8, 1.0), (0, 0.04, 0.0), sharp=1.5))
    parts.append(ball(0.03, hsv(0.12, 0.7, 1.0), (0, 0.2, 0.0), 8))
    parts.append(limb([(-0.62 * math.sin(0.85 * math.pi), 0.62 - 0.55 * math.cos(0.85 * math.pi) * -1, 0)] * 2, 0.01, hsv(0.12, 0.7, 1.0), 4)) if False else None
    return merge([p for p in parts if p is not None]), [count / 22, palette[0][0]]


def net(rng: random.Random):
    wood, cord = hsv(0.08, 0.6, 0.5), hsv(rng.choice([0.0, 0.12, 0.3, 0.58]), 0.35, 0.95)
    parts = [limb([(0, 0, 0), (0, 0.7, 0)], 0.035, wood, 8)]
    ang = np.linspace(0, 2 * np.pi, 33)
    ring = np.stack([0.34 * np.cos(ang), 0.95 + 0.34 * np.sin(ang) * 0.0 + 0.0, 0.34 * np.sin(ang)], 1)
    ring[:, 1] = 0.86
    parts.append(limb(ring, 0.025, wood, 8))
    for k in range(10):
        a = 2 * math.pi * k / 10
        path = [(0.34 * math.cos(a), 0.86, 0.34 * math.sin(a)), (0.3 * math.cos(a), 0.62, 0.3 * math.sin(a)), (0.16 * math.cos(a), 0.38, 0.16 * math.sin(a)), (0.0, 0.3, 0.0)]
        parts.append(limb(path, 0.007, cord, 5))
    for level, (radius, y) in enumerate([(0.31, 0.72), (0.25, 0.55), (0.14, 0.4)]):
        parts.append(limb(np.stack([radius * np.cos(ang), np.full_like(ang, y), radius * np.sin(ang)], 1), 0.006, cord, 5))
    parts.append(ball(0.05, hsv(0.08, 0.5, 0.35), (0, -0.0, 0), 8))
    return merge(parts), [cord[0], wood[2]]


def onion(rng: random.Random):
    c = rng.choice([hsv(0.07, 0.55, 0.85), hsv(0.92, 0.45, 0.65), hsv(0.12, 0.2, 0.95)])
    t = np.linspace(0, 1, 30)
    profile = np.stack([0.4 * np.sin(np.pi * t ** 0.8) ** 0.85 * (1 - 0.1 * t), (t - 0.4) * 0.95], 1)
    profile[0, 0] = 0.0
    profile[-1, 0] = 0.0
    body = P.lathe(profile, 32, False).colored(c)
    stripes(body, c, hsv(c[0] if False else 0.07, 0.4, 0.55), rng.choice([8, 10, 12]), axis=0, phase=0, width=0.08)
    parts = [body, cone(0.07, 0.22, hsv(0.2, 0.4, 0.8), (0, 0.5, 0))]
    for k in range(12):
        a = 6.28 * k / 12
        parts.append(limb([(0.08 * math.cos(a), -0.43, 0.08 * math.sin(a)), (0.16 * math.cos(a), -0.52, 0.16 * math.sin(a))], 0.008, hsv(0.1, 0.1, 0.9), 4))
    return merge(parts), [c[0], c[1]]


def pencil(rng: random.Random):
    c, length = hsv(rng.uniform(0.1, 0.16) if rng.random() < 0.6 else rng.random(), rng.uniform(0.7, 1.0), 1.0), rng.uniform(1.2, 1.5)
    parts = [place(disc(0.07, length, c, segments=6), (0, 0, 0), (0, 0, 90)), cone(0.07, 0.22, hsv(0.1, 0.35, 0.85), (length / 2, 0, 0), (0, 0, -90), 6),
             cone(0.025, 0.08, hsv(0, 0, 0.15), (length / 2 + 0.2, 0, 0), (0, 0, -90), 6), place(disc(0.075, 0.1, hsv(0, 0, 0.8), segments=10), (-length / 2 - 0.03, 0, 0), (0, 0, 90)),
             place(disc(0.07, 0.1, hsv(0.97, 0.45, 1.0), segments=10), (-length / 2 - 0.1, 0, 0), (0, 0, 90))]
    for k in range(3):
        parts.append(place(disc(0.0725, 0.02, hsv(0, 0, 0.9), segments=10), (-length / 2 - 0.0 + k * 0.02, 0, 0), (0, 0, 90)))
    return place(merge(parts), rotation=(0, 0, 40)), [length, c[0]]


def quill(rng: random.Random):
    vane, shaft = hsv(rng.random(), rng.uniform(0.0, 0.7), rng.uniform(0.8, 1.0)), hsv(0.12, 0.2, 0.95)
    t = np.linspace(0, 1, 16)
    path = np.stack([0.18 * np.sin(t * 2.2), t * 1.3, np.zeros_like(t)], 1)
    parts = [limb(path, lambda u: 0.022 * (1 - 0.6 * u), shaft, 8)]
    for z in (-1, 1):
        for k in range(3):
            tt = 0.25 + 0.2 * k
            i = int(tt * 15)
            parts.append(ellipsoid((0.07 + 0.015 * k, 0.28 - 0.04 * k, 0.012), vane, (path[i][0] + z * 0.08, path[i][1] + 0.0, 0), (0, 0, z * 18)))
    parts.append(cone(0.022, 0.12, hsv(0.0, 0.0, 0.2), (0, -0.1, 0), (0, 0, 180)))
    parts.append(disc(0.18, 0.015, hsv(0.0, 0.0, 0.9), (0.0, -0.1, 0.0)))
    return merge(parts), [vane[0], vane[1]]


GENERATORS.update({"ink": ink, "iron": iron, "igloo": igloo, "iguana": iguana, "jeep": jeep, "kite": kite, "motorcycle": motorcycle, "necklace": necklace, "net": net,
                   "onion": onion, "pencil": pencil, "quill": quill})
