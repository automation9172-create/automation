"""Batch 4 (words from the user's song first): kangaroo, parrot, turtle, octopus, rocket, jellyfish, volcano, quilt, nose, zipper.

Every generator returns (mesh, genome parameters, named parts) so the v3 identity rules can count and place the parts.
Objects face +z, like v3.
"""
from __future__ import annotations

import math
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import merge
from .identity import NamedParts
from .kits import ball, box, cone, disc, ellipsoid, hsv, limb, place
from .objects import GENERATORS


def _done(parts: NamedParts, params: list[float]):
    return merge([m for _n, m in parts]), params, parts


def kangaroo(rng: random.Random):
    fur = hsv(rng.uniform(0.06, 0.1), rng.uniform(0.35, 0.6), rng.uniform(0.55, 0.85))
    belly = hsv(0.09, 0.15, 0.95)
    parts: NamedParts = [("body", ellipsoid((0.27, 0.45, 0.27), fur, (0, 0.78, 0))), ("head", ellipsoid((0.15, 0.17, 0.17), fur, (0, 1.42, 0.06))), ("snout", ellipsoid((0.07, 0.07, 0.12), belly, (0, 1.38, 0.26))),
                         ("nose", ball(0.04, (0.1, 0.06, 0.06, 1), (0, 1.4, 0.37), 8))]
    for sx in (-1, 1):
        parts.append(("ear", ellipsoid((0.045, 0.2, 0.03), fur, (sx * 0.1, 1.68, 0.0), (0, 0, sx * -10))))
        parts.append(("eye", ball(0.03, (0.03, 0.03, 0.05, 1), (sx * 0.1, 1.46, 0.2), 8)))
        parts.append(("arm", limb([(sx * 0.2, 1.0, 0.18), (sx * 0.27, 0.86, 0.3)], 0.04, fur, 8)))
        parts.append(("leg", ellipsoid((0.1, 0.24, 0.15), fur, (sx * 0.16, 0.4, -0.02))))      # thigh
        parts.append(("leg", limb([(sx * 0.16, 0.3, -0.05), (sx * 0.16, 0.06, 0.14)], 0.05, fur, 8)))   # shin
        parts.append(("foot", ellipsoid((0.07, 0.04, 0.22), fur, (sx * 0.16, 0.03, 0.25))))
    parts.append(("pouch_marking", ellipsoid((0.17, 0.2, 0.05), belly, (0, 0.78, 0.25))))
    parts.append(("tail", limb([(0, 0.45, -0.22), (0, 0.2, -0.55), (0, 0.05, -0.95)], lambda u: 0.11 * (1 - 0.8 * u), fur, 10)))
    return _done(parts, [fur[0], fur[1], fur[2]])


def parrot(rng: random.Random):
    c1, c2, c3 = hsv(rng.choice([0.0, 0.33, 0.58, 0.12]), 0.85, 0.95), hsv(rng.random(), 0.9, 1.0), hsv(rng.random(), 0.9, 1.0)
    parts: NamedParts = [("body", ellipsoid((0.26, 0.45, 0.24), c1, (0, 0.62, 0), (8, 0, 0))), ("head", ball(0.2, c1, (0, 1.2, 0.04), 12)),
                         ("beak", merge([ellipsoid((0.07, 0.1, 0.1), hsv(0.1, 0.1, 0.95), (0, 1.16, 0.22), (-20, 0, 0)), cone(0.05, 0.12, hsv(0.1, 0.1, 0.9), (0, 1.12, 0.3), (-155, 0, 0))]))]
    for sx in (-1, 1):
        parts.append(("eye", ball(0.045, (1, 1, 0.9, 1), (sx * 0.13, 1.25, 0.14), 8)))
        parts.append(("pupil", ball(0.024, (0, 0, 0, 1), (sx * 0.15, 1.25, 0.17), 6)))
        parts.append(("wing", ellipsoid((0.08, 0.38, 0.17), c2, (sx * 0.27, 0.66, -0.02), (0, 0, sx * -8))))
        parts.append(("leg", limb([(sx * 0.09, 0.22, 0.02), (sx * 0.09, 0.03, 0.04)], 0.02, hsv(0.1, 0.1, 0.75), 6)))
    for k in range(4):
        parts.append(("tail", ellipsoid((0.045, 0.34, 0.025), [c2, c3, c2, c1][k], ((k - 1.5) * 0.07, 0.2, -0.2), (-25, 0, (k - 1.5) * 6))))
    for k in range(rng.randint(0, 3)):
        parts.append(("crest", cone(0.035, 0.18, c3, ((k - 1) * 0.06, 1.38, 0.0), (0, 0, (k - 1) * -18))))
    return _done(parts, [c1[0], c2[0], c3[0]])


def turtle(rng: random.Random):
    shell, skin = hsv(rng.uniform(0.08, 0.35), rng.uniform(0.4, 0.8), rng.uniform(0.35, 0.65)), hsv(rng.uniform(0.2, 0.3), rng.uniform(0.35, 0.6), rng.uniform(0.6, 0.85))
    dome = ellipsoid((0.5, 0.3, 0.62), shell, (0, 0.3, 0))
    scute = P.value_noise3(dome.pos * 6, rng.randrange(999)) > 0.15
    dome.col = np.where(scute[:, None], np.array(shell), np.array(hsv(0.14, 0.5, 0.35))).astype(np.float32)
    parts: NamedParts = [("body", dome), ("shell_rim", disc(0.55, 0.06, hsv(0.1, 0.4, 0.3), (0, 0.17, 0), segments=36)), ("neck", limb([(0, 0.25, 0.4), (0, 0.32, 0.62)], 0.09, skin, 10)),
                         ("head", ellipsoid((0.13, 0.11, 0.16), skin, (0, 0.34, 0.78))), ("tail", cone(0.05, 0.16, skin, (0, 0.15, -0.65), (-80, 0, 0)))]
    for sx in (-1, 1):
        parts.append(("eye", ball(0.035, (0, 0, 0, 1), (sx * 0.085, 0.4, 0.88), 8)))
        for sz in (-1, 1):
            parts.append(("leg", ellipsoid((0.09, 0.09, 0.14), skin, (sx * 0.42, 0.1, sz * 0.32))))
    return _done(parts, [shell[0], skin[0]])


def octopus(rng: random.Random):
    c = hsv(rng.choice([0.0, 0.8, 0.9, 0.05, 0.55]), rng.uniform(0.5, 0.85), rng.uniform(0.65, 0.95))
    parts: NamedParts = [("body", ellipsoid((0.45, 0.45, 0.42), c, (0, 0.95, 0), (0, 0, 0)))]
    for k in range(8):
        a = 2 * math.pi * k / 8
        r = 0.3
        path = [(r * math.cos(a), 0.7, r * math.sin(a)), (0.55 * math.cos(a + 0.2), 0.4, 0.55 * math.sin(a + 0.2)), (0.8 * math.cos(a - 0.25), 0.15, 0.8 * math.sin(a - 0.25)), (0.95 * math.cos(a + 0.1), 0.02, 0.95 * math.sin(a + 0.1))]
        parts.append(("tentacle", limb(path, lambda u: 0.12 * (1 - 0.8 * u), c, 10)))
    for sx in (-1, 1):
        parts.append(("eye", ball(0.1, (1, 1, 1, 1), (sx * 0.19, 1.0, 0.36), 10)))
        parts.append(("pupil", ball(0.055, (0, 0, 0, 1), (sx * 0.2, 1.0, 0.43), 8)))
    return _done(parts, [c[0], c[1]])


def rocket(rng: random.Random):
    body_c, fin_c, glass = hsv(rng.choice([0.0, 0.0, 0.6, 0.12]), rng.uniform(0.0, 0.2), 0.95), hsv(rng.choice([0.0, 0.58, 0.08]), 0.85, 0.85), hsv(0.58, 0.5, 0.55)
    t = np.linspace(0, 1, 30)
    profile = np.stack([0.26 * np.sin(np.pi * np.clip(t * 1.0, 0, 1)) ** 0.55 * (1 - 0.1 * t), (t - 0.5) * 1.5], 1)
    profile[0, 0] = profile[-1, 0] = 0.0
    parts: NamedParts = [("body", P.lathe(profile, 32, False).colored(body_c)), ("window", disc(0.1, 0.08, glass, (0, 0.2, 0.25), (90, 0, 0))), ("flame", cone(0.12, 0.35, hsv(0.08, 0.95, 1.0), (0, -0.78, 0), (180, 0, 0)))]
    parts.append(("nose", cone(0.2, 0.3, fin_c, (0, 0.45, 0))))
    for k in range(rng.choice([3, 4])):
        a = 360 * k / 4
        parts.append(("fin", place(ellipsoid((0.2, 0.22, 0.03), fin_c, (0.2, 0, 0), (0, 0, 20)), (0, -0.5, 0), (0, a, 0))))
    return _done(parts, [body_c[0], fin_c[0]])


def jellyfish(rng: random.Random):
    c = hsv(rng.choice([0.85, 0.5, 0.6, 0.95]), rng.uniform(0.35, 0.7), 0.97)
    bell = ellipsoid((0.5, 0.34, 0.5), c, (0, 0.95, 0))
    parts: NamedParts = [("body", bell)]
    for k in range(rng.randint(7, 12)):
        a = 2 * math.pi * k / 9 + rng.uniform(-0.2, 0.2)
        r = rng.uniform(0.1, 0.36)
        path = [(r * math.cos(a), 0.8, r * math.sin(a)), (r * 1.15 * math.cos(a + 0.4), 0.45, r * 1.15 * math.sin(a + 0.4)), (r * 0.8 * math.cos(a - 0.3), 0.1, r * 0.8 * math.sin(a - 0.3))]
        parts.append(("tentacle", limb(path, 0.025, hsv(c[0], 0.3, 1.0), 6)))
    for sx in (-1, 1):
        parts.append(("eye", ball(0.045, (0.05, 0.05, 0.1, 1), (sx * 0.15, 0.95, 0.42), 8)))
    return _done(parts, [c[0], c[1]])


def volcano(rng: random.Random):
    rock = hsv(rng.uniform(0.05, 0.1), rng.uniform(0.25, 0.5), rng.uniform(0.3, 0.5))
    profile = np.array([[0.0, 0.0], [0.9, 0.0], [0.55, 0.45], [0.28, 0.78], [0.22, 0.74], [0.0, 0.66]])
    parts: NamedParts = [("body", P.lathe(profile, 32, False).colored(rock))]
    for k in range(rng.randint(3, 5)):
        a = rng.uniform(0, 6.28)
        parts.append(("lava", place(ellipsoid((0.045, 0.2, 0.03), hsv(0.04, 0.95, 1.0), (0.0, 0, 0.3)), (0, 0.46, 0), (0, math.degrees(a), 0))))
    parts[1:] = [(n, place(m, (0, 0, 0), (0, 0, 0))) for n, m in parts[1:]]
    parts.append(("crater", disc(0.2, 0.04, hsv(0.04, 0.95, 1.0), (0, 0.745, 0))))
    for k in range(rng.randint(2, 4)):
        parts.append(("smoke", ball(0.14 + 0.03 * k, hsv(0, 0, 0.7 - 0.08 * k), (0.06 * k, 0.95 + 0.2 * k, 0.04 * k), 10)))
    return _done(parts, [rock[0], rock[2]])


def quilt(rng: random.Random):
    cols = [hsv(rng.random(), rng.uniform(0.4, 0.9), rng.uniform(0.75, 1.0)) for _ in range(rng.randint(3, 5))]
    n = rng.randint(4, 6)
    tiles = []
    for i in range(n):
        for j in range(n):
            tiles.append(box((0.96 / n, 0.86 / n, 0.045), cols[(i * 2 + j + rng.randrange(2)) % len(cols)], (-0.48 + (i + 0.5) * 0.96 / n, -0.43 + (j + 0.5) * 0.86 / n, 0.0), roundness=0.08))
    body = merge(tiles)
    bind = hsv(rng.random(), 0.7, 0.55)
    parts: NamedParts = [("body", body), ("backing", box((1.04, 0.94, 0.03), hsv(0.1, 0.2, 0.9), (0, 0, -0.03), roundness=0.05))]
    for pos_, size in (((0, 0.46, 0), (1.06, 0.06, 0.07)), ((0, -0.46, 0), (1.06, 0.06, 0.07)), ((0.52, 0, 0), (0.06, 0.94, 0.07)), ((-0.52, 0, 0), (0.06, 0.94, 0.07))):
        parts.append(("binding", box(size, bind, pos_, roundness=0.1)))
    return _done(parts, [n / 6, cols[0][0], bind[0]])


def nose(rng: random.Random):
    skin = hsv(rng.uniform(0.04, 0.1), rng.uniform(0.2, 0.5), rng.uniform(0.7, 0.95))
    dark = tuple(c * 0.55 for c in skin[:3]) + (1.0,)
    parts: NamedParts = [("body", ellipsoid((0.4, 0.45, 0.3), skin, (0, 0.2, 0))), ("bridge", ellipsoid((0.17, 0.4, 0.17), skin, (0, 0.62, 0.12))), ("tip", ball(0.2, skin, (0, 0.03, 0.34), 12))]
    for sx in (-1, 1):
        parts.append(("wing", ball(0.15, skin, (sx * 0.24, 0.05, 0.28), 10)))
        parts.append(("nostril", ellipsoid((0.07, 0.09, 0.07), dark, (sx * 0.1, -0.08, 0.46), (30, 0, sx * 10))))
    return _done(parts, [skin[0], skin[1]])


def zipper(rng: random.Random):
    tape, metal = hsv(rng.random(), rng.uniform(0.5, 0.9), rng.uniform(0.35, 0.8)), hsv(0.12, rng.uniform(0.0, 0.5), rng.uniform(0.75, 0.95))
    length = rng.uniform(1.05, 1.3)
    parts: NamedParts = [("body", merge([box((0.12, length, 0.03), tape, (-0.1, 0, 0), roundness=0.1), box((0.12, length, 0.03), tape, (0.1, 0, 0), roundness=0.1)]))]
    teeth = [box((0.05, 0.035, 0.05), metal, (0.025 * (-1) ** k, -length / 2 + 0.2 + k * 0.05, 0.02), roundness=0.4) for k in range(int((length - 0.5) / 0.05))]
    parts.append(("teeth", merge(teeth)))
    slider_y = rng.uniform(-0.1, 0.4)
    parts.append(("slider", box((0.16, 0.14, 0.08), metal, (0, slider_y, 0.05), roundness=0.3)))
    parts.append(("pull", ellipsoid((0.07, 0.14, 0.02), metal, (0, slider_y - 0.2, 0.06))))
    parts.append(("stop", box((0.18, 0.06, 0.06), metal, (0, -length / 2 + 0.1, 0.03), roundness=0.2)))
    return _done(parts, [length, tape[0], metal[1]])


GENERATORS.update({"kangaroo": kangaroo, "parrot": parrot, "turtle": turtle, "octopus": octopus, "rocket": rocket, "jellyfish": jellyfish, "volcano": volcano, "quilt": quilt, "nose": nose, "zipper": zipper})
