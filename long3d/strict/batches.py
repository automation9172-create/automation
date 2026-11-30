"""Object generators, added batch by batch (most-used words first). Each returns (mesh, genome parameters)."""
from __future__ import annotations

import math
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import merge
from .kits import (ball, bend_up, box, cone, disc, ellipsoid, hsv, limb, place, shade_by_height, spots, stripes, wheel)
from .objects import GENERATORS


# ── quadruped kit: dog, cat, horse, giraffe, goat, elephant, lion, tiger, zebra, rabbit, ... ─────────────────────
def quadruped(rng: random.Random, spec: dict):
    rx, ry, rz = spec["body"]
    leg_len, leg_r = spec["leg"]
    fur, belly, dark = spec["fur"], spec.get("belly", spec["fur"]), spec.get("dark", hsv(0.07, 0.5, 0.15))
    body_y = leg_len + ry * 0.85
    body = ellipsoid((rx, ry, rz), fur, (0, body_y, 0))
    pattern = spec.get("pattern")
    if pattern == "spots":
        spots(body, fur, spec["pattern_colour"], rng, spec.get("freq", 4.0), spec.get("cut", 0.62))
    elif pattern == "stripes":
        stripes(body, fur, spec["pattern_colour"], spec.get("count", 8), axis=0, phase=rng.uniform(0, 6), width=spec.get("width", 0.4))
    parts = [body]
    # neck and head
    neck, head_r = spec.get("neck", 0.0), spec["head"]
    hx = rx * 0.85 + neck * math.cos(math.radians(spec.get("neck_angle", 50))) + head_r * 0.4
    hy = body_y + ry * 0.35 + neck * math.sin(math.radians(spec.get("neck_angle", 50)))
    if neck > 0.01:
        parts.append(limb([(rx * 0.7, body_y + ry * 0.2, 0), ((rx * 0.7 + hx) / 2, (body_y + hy) / 2 + 0.03, 0), (hx - head_r * 0.4, hy - head_r * 0.2, 0)], lambda u: spec.get("neck_r", 0.16) * (1 - 0.35 * u), fur, 12))
    head = ellipsoid((head_r * spec.get("head_stretch", 1.0), head_r, head_r * 0.9), fur, (hx, hy, 0))
    if pattern == "stripes":
        stripes(head, fur, spec["pattern_colour"], 5, axis=1, phase=rng.uniform(0, 6), width=0.35)
    parts.append(head)
    snout_len, snout_r = spec.get("snout", (head_r * 0.7, head_r * 0.55))
    if snout_len > 0:
        parts.append(ellipsoid((snout_len, snout_r, snout_r * 0.95), spec.get("snout_colour", belly), (hx + head_r * 0.8, hy - head_r * 0.25, 0)))
        parts.append(ball(head_r * 0.18, dark, (hx + head_r * 0.8 + snout_len * 0.85, hy - head_r * 0.18, 0), 8))
    for sz in (-1, 1):   # eyes
        parts.append(ball(head_r * 0.14, (0.05, 0.05, 0.08, 1.0), (hx + head_r * 0.55, hy + head_r * 0.2, sz * head_r * 0.5), 8))
    # ears
    ear, es = spec.get("ears", "point"), spec.get("ear_size", head_r * 0.7)
    for sz in (-1, 1):
        ex, ey = hx - head_r * 0.1, hy + head_r * 0.75
        if ear == "point":
            parts.append(cone(es * 0.45, es, fur, (ex, ey, sz * head_r * 0.45), (0, 0, -8)))
        elif ear == "long":
            parts.append(ellipsoid((es * 0.2, es, es * 0.12), fur, (ex, ey + es * 0.8, sz * head_r * 0.3), (sz * 12, 0, -6)))
        elif ear == "floppy":
            parts.append(ellipsoid((es * 0.3, es * 0.6, es * 0.15), spec.get("ear_colour", dark), (ex, ey - es * 0.5, sz * head_r * 0.85), (sz * 15, 0, 0)))
        elif ear == "round":
            parts.append(ball(es * 0.5, fur, (ex, ey, sz * head_r * 0.55), 8))
    if spec.get("horns"):
        parts.append(cone(head_r * 0.12, head_r * 0.7, hsv(0.12, 0.2, 0.95), (hx, hy + head_r * 0.9, 0)))
    if spec.get("ossicones"):
        for sz in (-1, 1):
            parts.append(limb([(hx, hy + head_r * 0.8, sz * head_r * 0.25), (hx, hy + head_r * 1.5, sz * head_r * 0.25)], head_r * 0.1, fur, 8))
            parts.append(ball(head_r * 0.18, dark, (hx, hy + head_r * 1.55, sz * head_r * 0.25), 8))
    if spec.get("trunk"):
        parts.append(limb([(hx + head_r * 0.7, hy - head_r * 0.2, 0), (hx + head_r * 1.5, hy - head_r * 1.0, 0), (hx + head_r * 1.7, hy - head_r * 1.9, 0)], lambda u: head_r * 0.42 * (1 - 0.45 * u), fur, 12))
    if spec.get("mane"):
        for k in range(6):
            parts.append(ellipsoid((head_r * 0.32, head_r * 0.5, head_r * 0.2), spec["mane"], (hx - head_r * 0.3 - k * 0.04, hy + head_r * 0.7 - k * head_r * 0.22 + neck * 0.0, 0), (0, 0, 20)))
    if spec.get("lion_mane"):
        parts.append(ellipsoid((head_r * 0.7, head_r * 1.25, head_r * 1.25), spec["lion_mane"], (hx - head_r * 0.35, hy, 0)))
        parts.append(ellipsoid((head_r, head_r, head_r * 0.85), fur, (hx + head_r * 0.15, hy, 0)))
    # legs
    for fx in (-0.55, 0.55):
        for fz in (-0.55, 0.55):
            top = (rx * fx, body_y - ry * 0.3, rz * fz)
            parts.append(limb([top, (rx * fx, leg_len * 0.5, rz * fz), (rx * fx, leg_r, rz * fz)], leg_r, fur, 8))
            parts.append(ball(leg_r * 1.25, spec.get("hoof", dark if spec.get("hooves") else fur), (rx * fx, leg_r * 0.8, rz * fz), 8))
    # tail
    tail = spec.get("tail", "curl")
    base = (-rx * 0.95, body_y + ry * 0.2, 0)
    if tail == "curl":
        parts.append(limb([base, (base[0] - 0.2, base[1] + 0.18, 0), (base[0] - 0.12, base[1] + 0.42, 0)], 0.045, fur, 8))
    elif tail == "long":
        parts.append(limb([base, (base[0] - 0.25, base[1] - 0.05, 0), (base[0] - 0.4, base[1] - 0.3, 0)], lambda u: 0.05 * (1 - 0.3 * u), spec.get("tail_colour", fur), 8))
        if spec.get("tail_tuft"):
            parts.append(ball(0.07, spec["tail_tuft"], (base[0] - 0.4, base[1] - 0.32, 0), 8))
    elif tail == "short":
        parts.append(ball(0.07, spec.get("tail_colour", fur), (base[0] - 0.05, base[1] + 0.05, 0), 8))
    elif tail == "horse":
        parts.append(limb([base, (base[0] - 0.12, base[1] - 0.1, 0), (base[0] - 0.16, base[1] - 0.4, 0)], 0.06, spec.get("mane", fur), 8))
    mesh = merge(parts)
    return mesh


def _fur(rng, hues):
    h = rng.choice(hues)
    return hsv(h, rng.uniform(0.3, 0.75), rng.uniform(0.35, 0.8))


def dog(rng: random.Random):
    fur = rng.choice([hsv(0.08, 0.55, 0.62), hsv(0.1, 0.35, 0.85), hsv(0.07, 0.2, 0.25), hsv(0.09, 0.15, 0.95), hsv(0.06, 0.6, 0.4)])
    spec = dict(body=(rng.uniform(0.4, 0.5), 0.24, 0.2), leg=(rng.uniform(0.18, 0.26), 0.075), fur=fur, belly=hsv(0.1, 0.15, 0.95), head=rng.uniform(0.2, 0.24),
                snout=(0.12, 0.08), ears=rng.choice(["floppy", "point"]), ear_size=0.2, ear_colour=hsv(0.06, 0.55, 0.3), tail="short", neck=0.05, neck_angle=35,
                pattern=rng.choice([None, "spots"]), pattern_colour=hsv(0.07, 0.3, 0.25), freq=3, cut=0.7)
    return quadruped(rng, spec), [spec["body"][0], spec["leg"][0], spec["head"], float(spec["ears"] == "floppy"), fur[0], fur[1]]


def horse(rng: random.Random):
    fur = rng.choice([hsv(0.07, 0.65, 0.5), hsv(0.09, 0.3, 0.9), hsv(0.07, 0.1, 0.18), hsv(0.08, 0.5, 0.35), hsv(0.1, 0.45, 0.7)])
    mane = rng.choice([hsv(0.07, 0.3, 0.15), hsv(0.12, 0.3, 0.95), hsv(0.07, 0.6, 0.3)])
    spec = dict(body=(0.52, 0.27, 0.22), leg=(0.48, 0.06), fur=fur, head=0.18, head_stretch=1.6, neck=0.4, neck_angle=55, neck_r=0.15, snout=(0.0, 0.0), ears="point", ear_size=0.14,
                mane=mane, tail="horse", hooves=True)
    return quadruped(rng, spec), [0.5, 0.5, 0.38, fur[0], fur[1], mane[2]]


def giraffe(rng: random.Random):
    base = hsv(rng.uniform(0.1, 0.13), rng.uniform(0.35, 0.55), rng.uniform(0.85, 1.0))
    spec = dict(body=(0.4, 0.24, 0.19), leg=(0.55, 0.055), fur=base, head=0.12, head_stretch=1.5, neck=0.95, neck_angle=76, neck_r=0.095, snout=(0.0, 0.0), ears="round", ear_size=0.07,
                ossicones=True, tail="long", tail_tuft=hsv(0.07, 0.6, 0.25), pattern="spots", pattern_colour=hsv(0.07, rng.uniform(0.6, 0.8), rng.uniform(0.3, 0.45)), freq=rng.uniform(5, 8), cut=rng.uniform(0.5, 0.58), hooves=True)
    return quadruped(rng, spec), [base[0], base[1], spec["freq"] / 8, spec["cut"]]


def dolphin(rng: random.Random):
    length, arc = rng.uniform(1.4, 1.7), rng.uniform(0.25, 0.5)
    t = np.linspace(0, 1, 28)
    path = np.stack([(t - 0.5) * length, arc * np.sin(np.pi * t) * 0.6 - 0.1 * (1 - t) ** 3, np.zeros_like(t)], 1)
    body = P.tube(path, lambda u: 0.2 * np.sin(np.pi * min(1, max(0.0, u * 0.92 + 0.05))) ** 0.7 + 0.015, 14)
    top, belly = hsv(rng.uniform(0.55, 0.6), rng.uniform(0.25, 0.5), rng.uniform(0.55, 0.75)), hsv(0.55, 0.05, 0.98)
    shade_by_height(body, top, belly, split=float(body.pos[:, 1].mean()) - 0.02)
    parts = [body]
    mid = (path[len(path) // 2][0], path[len(path) // 2][1])
    parts.append(place(cone(0.1, 0.28, top, rotation=(0, 0, 0)), (mid[0] - 0.05, mid[1] + 0.17, 0), (0, 0, 25)))
    tail_end = path[2]
    for sz in (-1, 1):
        parts.append(ellipsoid((0.04, 0.2, 0.09), top, (tail_end[0] - 0.05, tail_end[1] + 0.03, sz * 0.12), (sz * 22, 0, 0)))
    parts.append(ellipsoid((0.17, 0.045, 0.05), belly, (path[-1][0] + 0.02, path[-1][1] - 0.02, 0)))
    for sz in (-1, 1):
        parts.append(ellipsoid((0.2, 0.04, 0.09), top, (mid[0] + 0.25, mid[1] - 0.12, sz * 0.16), (0, sz * 15, -35)))
        parts.append(ball(0.028, (0.03, 0.03, 0.05, 1), (path[-4][0] + 0.02, path[-4][1] + 0.05, sz * 0.15), 8))
    return merge(parts), [length, arc, top[0], top[1]]


def bee(rng: random.Random):
    a, b = hsv(rng.uniform(0.12, 0.16), 0.95, 1.0), hsv(0.08, 0.5, 0.12)
    body = ellipsoid((0.34, 0.25, 0.25), a)
    stripes(body, a, b, rng.choice([3, 4]), axis=0, phase=rng.uniform(0, 3), width=0.45)
    parts = [body, ball(0.17, b, (0.42, 0.04, 0)), cone(0.05, 0.16, b, (-0.42, -0.02, 0), (0, 0, 90))]
    for sz in (-1, 1):
        parts.append(ellipsoid((0.17, 0.02, 0.1), hsv(0.55, 0.2, 1.0), (0.0, 0.3, sz * 0.2), (sz * 25, 0, 20)))
        parts.append(ellipsoid((0.13, 0.015, 0.075), hsv(0.55, 0.15, 1.0), (-0.1, 0.27, sz * 0.18), (sz * 25, 0, 12)))
        parts.append(limb([(0.5, 0.12, sz * 0.04), (0.6, 0.28, sz * 0.1), (0.62, 0.36, sz * 0.12)], 0.012, b, 6))
        parts.append(ball(0.03, hsv(0.55, 0.1, 1.0), (0.46, 0.08, sz * 0.12), 8))
    for k in range(3):
        for sz in (-1, 1):
            parts.append(limb([(0.14 - k * 0.14, -0.2, sz * 0.1), (0.14 - k * 0.14, -0.33, sz * 0.14)], 0.014, b, 6))
    return merge(parts), [a[0], b[2], 1.0]


def butterfly(rng: random.Random):
    c1, c2, c3 = hsv(rng.random(), rng.uniform(0.6, 0.95), 0.95), hsv(rng.random(), rng.uniform(0.5, 0.9), 1.0), hsv(0.07, 0.2, 0.12)
    parts = []
    for sx in (-1, 1):
        for big, (px, py, size, c) in enumerate([(0.34, 0.14, (0.4, 0.32), c1), (0.22, -0.2, (0.26, 0.24), c2)]):
            wing = ellipsoid((size[0], size[1], 0.025), c, (sx * px, py, 0), (0, 0, sx * (-20 if big == 0 else 25)), 0.85)
            dist = np.hypot(wing.pos[:, 0] - sx * px, wing.pos[:, 1] - py)
            ring = (np.sin(dist * rng.uniform(14, 22)) > 0.2)
            other = np.where((dist > size[0] * 0.85)[:, None], np.array(c3), np.array((1.0, 1.0, 1.0, 1.0)))
            wing.col = np.where(ring[:, None], np.array(c), other).astype(np.float32)
            parts.append(wing)
    parts.append(ellipsoid((0.045, 0.34, 0.045), c3, (0, 0, 0)))
    parts.append(ball(0.06, c3, (0, 0.34, 0.01), 8))
    for sx in (-1, 1):
        parts.append(limb([(sx * 0.02, 0.38, 0), (sx * 0.1, 0.55, 0), (sx * 0.16, 0.6, 0)], 0.01, c3, 6))
        parts.append(ball(0.02, c3, (sx * 0.16, 0.6, 0), 6))
    return merge(parts), [c1[0], c2[0], 1.0]


def camera(rng: random.Random):
    body_c = rng.choice([hsv(0.0, 0.0, 0.12), hsv(0.6, 0.1, 0.7), hsv(0.0, 0.8, 0.7), hsv(0.58, 0.5, 0.35)])
    parts = [box((1.0, 0.6, 0.38), body_c, (0, 0, 0), roundness=0.35), box((0.3, 0.16, 0.2), body_c, (-0.2, 0.36, 0)), box((0.2, 0.12, 0.1), hsv(0.12, 0.2, 0.95), (0.33, 0.32, 0.02), roundness=0.5)]
    lens = rng.uniform(0.2, 0.26)
    parts.append(disc(lens + 0.04, 0.14, hsv(0.0, 0.0, 0.7), (0.05, 0.0, 0.25), (90, 0, 0)))
    parts.append(disc(lens, 0.22, hsv(0.0, 0.0, 0.1), (0.05, 0.0, 0.3), (90, 0, 0)))
    parts.append(disc(lens * 0.7, 0.24, hsv(0.6, 0.7, 0.35), (0.05, 0.0, 0.31), (90, 0, 0)))
    parts.append(ball(lens * 0.22, hsv(0.55, 0.3, 0.95), (0.0, 0.05, 0.43), 8))
    parts.append(disc(0.05, 0.05, hsv(0.0, 0.7, 0.8), (0.32, 0.36 + 0.07, 0.0)))
    parts.append(box((1.02, 0.14, 0.4), hsv(0.07, 0.4, 0.35), (0.0, -0.18, 0.0), roundness=0.3))
    return merge(parts), [lens, body_c[0], body_c[2]]


def car(rng: random.Random):
    c = hsv(rng.random(), rng.uniform(0.6, 0.95), rng.uniform(0.7, 0.95))
    length, cabin = rng.uniform(1.2, 1.4), rng.uniform(0.5, 0.75)
    glass = hsv(0.58, 0.45, 0.35)
    parts = [box((length, 0.32, 0.6), c, (0, 0.28, 0), roundness=0.4), box((cabin, 0.3, 0.52), c, (-0.08, 0.55, 0), roundness=0.5),
             box((cabin * 0.93, 0.2, 0.54), glass, (-0.08, 0.57, 0), roundness=0.4)]
    for sx in (-0.38, 0.38):
        for sz in (-0.3, 0.3):
            parts.append(wheel(0.14, 0.12, hsv(0, 0, 0.08), hsv(0, 0, 0.75), (sx * length / 1.2, 0.14, sz)))
    for sz in (-0.2, 0.2):
        parts.append(ball(0.06, hsv(0.15, 0.5, 1.0), (length / 2, 0.3, sz), 8))
        parts.append(ball(0.045, hsv(0.0, 0.9, 0.9), (-length / 2, 0.3, sz), 8))
    return place(merge(parts), rotation=(0, -90, 0)), [length, cabin, c[0], c[1]]


def flower(rng: random.Random):
    petals, hue = rng.randint(5, 10), rng.random()
    petal_c, centre = hsv(hue, rng.uniform(0.5, 0.9), 1.0), hsv(rng.uniform(0.1, 0.14), 0.9, 1.0)
    green = hsv(0.3, 0.7, 0.5)
    head_y = 0.95
    parts = [limb([(0, 0, 0), (rng.uniform(-0.05, 0.05), head_y / 2, 0), (0, head_y, 0)], 0.035, green, 8), ball(0.15, centre, (0, head_y, 0.03), 10)]
    for k in range(petals):
        a = 360 * k / petals
        parts.append(place(ellipsoid((0.2, 0.09, 0.035), petal_c, (0.28, 0, 0)), (0, head_y, 0), (0, 0, a)))
    for k in range(petals):
        a = 360 * (k + 0.5) / petals
        parts.append(place(ellipsoid((0.15, 0.07, 0.03), hsv(hue + 0.03, 0.7, 1.0), (0.22, 0, 0.03)), (0, head_y, 0), (0, 0, a)))
    for sx in (-1, 1):
        parts.append(ellipsoid((0.2, 0.06, 0.02), green, (sx * 0.17, 0.35 + 0.05 * sx, 0), (0, 0, sx * 28)))
    return merge(parts), [petals / 10, hue, centre[0]]


def frog(rng: random.Random):
    c = hsv(rng.uniform(0.25, 0.36), rng.uniform(0.6, 0.9), rng.uniform(0.55, 0.85))
    belly, dark = hsv(0.2, 0.25, 0.95), hsv(0.3, 0.8, 0.3)
    body = ellipsoid((0.46, 0.3, 0.38), c, (0, 0.32, 0))
    spots(body, c, dark, rng, 4.0, 0.68)
    parts = [body, ellipsoid((0.3, 0.12, 0.3), belly, (0.05, 0.22, 0)), ellipsoid((0.3, 0.05, 0.3), hsv(0.0, 0.5, 0.5), (0.22, 0.34, 0))]
    for sz in (-1, 1):
        parts.append(ball(0.12, c, (0.22, 0.6, sz * 0.19), 10))
        parts.append(ball(0.075, (1, 1, 0.8, 1), (0.28, 0.63, sz * 0.2), 8))
        parts.append(ball(0.04, (0.02, 0.02, 0.04, 1), (0.33, 0.63, sz * 0.2), 8))
        parts.append(ellipsoid((0.24, 0.11, 0.1), c, (-0.28, 0.22, sz * 0.38), (0, sz * -10, 0)))
        parts.append(ellipsoid((0.2, 0.04, 0.13), c, (-0.14, 0.06, sz * 0.5)))
        parts.append(ellipsoid((0.12, 0.08, 0.07), c, (0.3, 0.1, sz * 0.3)))
        parts.append(ellipsoid((0.1, 0.03, 0.09), c, (0.4, 0.04, sz * 0.32)))
    return place(merge(parts), rotation=(0, -90, 0)), [c[0], c[1], c[2]]


def hamburger(rng: random.Random):
    bun, sesame = hsv(0.09, rng.uniform(0.55, 0.75), rng.uniform(0.75, 0.9)), hsv(0.12, 0.1, 1.0)
    parts, y = [], 0.0
    parts.append(ellipsoid((0.5, 0.13, 0.5), bun, (0, 0.06, 0), sharp=0.7))
    y = 0.14
    layers = [("patty", hsv(0.06, 0.6, 0.28), 0.5, 0.13), ("cheese", hsv(0.12, 0.9, 1.0), 0.55, 0.03), ("tomato", hsv(0.0, 0.85, 0.85), 0.46, 0.05), ("lettuce", hsv(0.28, 0.7, 0.7), 0.56, 0.06)]
    order = layers[:]
    rng.shuffle(order)
    for name, colour, radius, thick in order:
        if name == "cheese":
            parts.append(box((radius * 1.8, thick, radius * 1.8), colour, (0, y + thick / 2, 0), (0, 45, 0), roundness=0.05))
        elif name == "lettuce":
            layer = P.noise_displace(disc(radius, thick, colour, (0, y + thick / 2, 0), segments=40), 7, 0.03, rng.randrange(999))
            parts.append(layer)
        else:
            parts.append(disc(radius, thick, colour, (0, y + thick / 2, 0), segments=36))
        y += thick
    top = ellipsoid((0.5, 0.3, 0.5), bun, (0, y + 0.1, 0), sharp=0.7)
    parts.append(top)
    for _ in range(rng.randint(10, 18)):
        a, r = rng.uniform(0, 6.28), rng.uniform(0.0, 0.32)
        parts.append(ellipsoid((0.04, 0.015, 0.025), sesame, (r * math.cos(a), y + 0.1 + 0.3 * math.sqrt(max(0.0, 1 - (r / 0.5) ** 2)) - 0.02, r * math.sin(a)), (0, rng.uniform(0, 180), 0)))
    return merge(parts), [bun[0], bun[1], y]


def hat(rng: random.Random):
    c = rng.choice([hsv(0.0, 0.0, 0.1), hsv(rng.random(), 0.85, 0.85), hsv(0.08, 0.6, 0.55), hsv(0.6, 0.7, 0.6)])
    band = hsv(rng.random(), 0.8, 0.95)
    kind = rng.choice(["top", "sun", "cap"])
    if kind == "top":
        parts = [disc(0.6, 0.06, c, (0, 0.03, 0), segments=36), disc(0.36, 0.58, c, (0, 0.32, 0)), disc(0.375, 0.1, band, (0, 0.14, 0)), disc(0.36, 0.04, c, (0, 0.62, 0))]
    elif kind == "sun":
        parts = [disc(0.75, 0.04, c, (0, 0.02, 0), segments=40), ellipsoid((0.4, 0.28, 0.4), c, (0, 0.14, 0), sharp=0.9), disc(0.41, 0.09, band, (0, 0.1, 0))]
    else:
        parts = [ellipsoid((0.45, 0.34, 0.45), c, (0, 0.2, 0), sharp=0.9), ellipsoid((0.4, 0.03, 0.3), c, (0.5, 0.04, 0), (0, 0, -6)), ball(0.07, band, (0, 0.54, 0), 8)]
    return merge(parts), [["top", "sun", "cap"].index(kind) / 2, c[0], band[0]]


GENERATORS.update({"dog": dog, "horse": horse, "giraffe": giraffe, "dolphin": dolphin, "bee": bee, "butterfly": butterfly, "camera": camera, "car": car,
                   "flower": flower, "frog": frog, "hamburger": hamburger, "hat": hat})
