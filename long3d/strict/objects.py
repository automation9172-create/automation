"""Objects generated at runtime from seeded genomes (no stored drawing is read).

Each generator returns a 3D mesh about one unit tall whose proportions, colours and details are sampled, plus a genome
vector for the visual registry. A word with no generator here returns ``None`` and the caller falls back to the stored
picture (a logged, counted repeat).
"""
from __future__ import annotations

import colorsys
import math
import random
from collections.abc import Callable

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import Mesh, merge, smooth_normals, transform
from ..g3d.xform import compose, rot, scale, translate

GENOME_DIM = 16


def hsv(h: float, s: float, v: float, a: float = 1.0) -> tuple[float, float, float, float]:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v)))
    return (r, g, b, a)


def _paint(mesh: Mesh, colour_of: Callable[[np.ndarray], np.ndarray]) -> Mesh:
    """Per-vertex colours from a function of vertex positions (n, 3) -> (n, 4)."""
    mesh.col = colour_of(mesh.pos).astype(np.float32)
    return mesh


def _noise(pos: np.ndarray, freq: float, seed: int) -> np.ndarray:
    return P.value_noise3(pos * freq, seed) * 0.5 + 0.5


def _dimple(mesh: Mesh, depth: float, radius: float, top: bool = True) -> Mesh:
    """Press a dimple into the top (or bottom) pole."""
    pos = mesh.pos.copy()
    top_y = pos[:, 1].max() if top else pos[:, 1].min()
    horizontal = np.hypot(pos[:, 0], pos[:, 2])
    pull = np.clip(1 - horizontal / radius, 0, 1) ** 1.5 * depth
    pos[:, 1] += -pull if top else pull
    out = Mesh(pos, mesh.idx.copy(), None, None if mesh.col is None else mesh.col.copy())
    out.nrm = smooth_normals(out.pos, out.idx)
    return out


def _stem(rng: random.Random, height: float, base_y: float, colour: tuple[float, float, float, float], bend: float = 0.1) -> Mesh:
    t = np.linspace(0, 1, 8)
    path = np.stack([bend * t ** 2, base_y + height * t, np.zeros_like(t)], 1)
    return P.tube(path, lambda u: 0.035 * (1 - 0.4 * u), 8).colored(colour)


def _leaf(length: float, width: float, colour, position: tuple[float, float, float], angle: float) -> Mesh:
    leaf = P.superellipsoid(length / 2, width / 2, 0.012, 1.0, 1.0, 9, 16).colored(colour)
    return transform(leaf, compose(translate(*position), rot("z", angle), translate(length / 2, 0, 0)))


def _balanced(mesh: Mesh) -> Mesh:
    """Centre the mesh and scale it to about one unit tall."""
    lo, hi = mesh.bbox()
    centre = (lo + hi) / 2
    extent = max(float(np.max(hi - lo)), 1e-6)   # largest side, so flat things (donut, ring) are not blown up
    out = transform(mesh.copy().with_normals(), compose(scale(1.0 / extent), translate(-centre[0], -centre[1], -centre[2])))
    return out


# ── the generators: each takes (rng) and returns (mesh, genome parameters) ────────────────
def apple(rng: random.Random):
    w, h, e = rng.uniform(0.85, 1.1), rng.uniform(0.85, 1.05), rng.uniform(0.75, 0.95)
    pick = rng.random()   # a kids' apple is red most of the time, sometimes green, rarely golden
    hue = rng.uniform(0.985, 1.02) % 1.0 if pick < 0.75 else (rng.uniform(0.22, 0.28) if pick < 0.92 else rng.uniform(0.12, 0.14))
    body = P.superellipsoid(0.5 * w, 0.46 * h, 0.5 * w, rng.uniform(0.95, 1.05), 1.0, 21, 32)
    body = _dimple(_dimple(body, rng.uniform(0.1, 0.18), 0.24), rng.uniform(0.03, 0.07), 0.2, top=False)
    base = hsv(hue, rng.uniform(0.8, 0.95), rng.uniform(0.75, 0.92))
    seed = rng.randrange(1000)
    body = _paint(body, lambda p: np.array(base) * (0.82 + 0.3 * _noise(p, 3.0, seed))[:, None] * np.array([1, 1, 1, 0]) + np.array([0, 0, 0, 1]))
    parts = [body, _stem(rng, 0.24, 0.2 * h, hsv(0.08, 0.6, 0.35), rng.uniform(-0.08, 0.08)), _leaf(0.3, 0.13, hsv(0.3, 0.75, 0.55), (0.03, 0.36 * h, 0.02), rng.uniform(15, 35))]
    return merge(parts), [w, h, e, hue, base[1], base[2]]


def orange(rng: random.Random):
    s, hue = rng.uniform(0.9, 1.1), rng.uniform(0.06, 0.1)
    body = P.noise_displace(P.sphere(0.5 * s, 22, 34), rng.uniform(8, 14), rng.uniform(0.01, 0.025), rng.randrange(1000))
    body = _paint(body, lambda p: np.tile(hsv(hue, rng.uniform(0.85, 1), rng.uniform(0.85, 1)), (len(p), 1)))
    nub = transform(P.sphere(0.06, 8, 12).colored(hsv(0.25, 0.6, 0.45)), translate(0, 0.5 * s - 0.01, 0))
    return merge([body, nub, _leaf(0.25, 0.1, hsv(0.3, 0.7, 0.5), (0.02, 0.5 * s, 0), rng.uniform(15, 35))]), [s, hue]


def lemon(rng: random.Random):
    length, girth = rng.uniform(0.88, 1.0), rng.uniform(0.82, 0.95)
    t = np.linspace(0, 1, 28)
    profile = np.stack([0.5 * girth * np.sin(np.pi * t) ** 0.75 + 0.0, (t - 0.5) * length], 1)
    profile[0, 0] = profile[-1, 0] = 0.0
    body = P.noise_displace(P.lathe(profile, 32, False), 10, 0.012, rng.randrange(1000))
    hue = rng.uniform(0.14, 0.18)
    body.colored(hsv(hue, rng.uniform(0.8, 1), rng.uniform(0.9, 1)))
    return merge([body, _leaf(0.25, 0.1, hsv(0.3, 0.6, 0.5), (0, 0.5 * length - 0.02, 0), rng.uniform(20, 40))]), [length, girth, hue]


def tomato(rng: random.Random):
    w, h = rng.uniform(0.95, 1.1), rng.uniform(0.75, 0.9)
    body = _dimple(_dimple(P.superellipsoid(0.5 * w, 0.5 * h, 0.5 * w, 1.0, 1.0, 21, 32), 0.07, 0.25), 0.03, 0.2, top=False)
    hue = rng.uniform(0.985, 1.025) % 1.0   # tomato red (0.95 read as pink)
    body.colored(hsv(hue, rng.uniform(0.85, 0.97), rng.uniform(0.8, 0.95)))
    parts = [body]
    for k in range(rng.randint(5, 7)):
        parts.append(_leaf(0.28, 0.07, hsv(0.3, 0.7, 0.5), (0, 0.5 * h - 0.04, 0), 8 + rng.uniform(-6, 6)))
        parts[-1] = transform(parts[-1], rot("y", k * 360 / 6 + rng.uniform(-10, 10)))
    return merge(parts), [w, h, hue]


def pumpkin(rng: random.Random):
    w, h, ribs = rng.uniform(1.0, 1.25), rng.uniform(0.75, 0.95), rng.randint(8, 12)
    body = _dimple(_dimple(P.superellipsoid(0.5 * w, 0.5 * h, 0.5 * w, 1.0, 1.0, 21, 48), 0.08, 0.2), 0.05, 0.2, top=False)
    angle = np.arctan2(body.pos[:, 2], body.pos[:, 0])
    pos = body.pos.copy()
    pos[:, 0] *= 1 + 0.09 * np.cos(ribs * angle)
    pos[:, 2] *= 1 + 0.09 * np.cos(ribs * angle)
    body = Mesh(pos, body.idx, None, None)
    body.nrm = smooth_normals(body.pos, body.idx)
    hue = rng.uniform(0.06, 0.1)
    body.colored(hsv(hue, rng.uniform(0.85, 1), rng.uniform(0.85, 1)))
    stem = _stem(rng, 0.2, 0.42 * h, hsv(0.25, 0.5, 0.35), rng.uniform(0.0, 0.12))
    return merge([body, stem]), [w, h, ribs / 12, hue]


def egg(rng: random.Random):
    length, narrow = rng.uniform(1.15, 1.35), rng.uniform(0.0, 0.25)
    t = np.linspace(0, 1, 30)
    u = 2 * t - 1
    profile = np.stack([0.46 * np.sqrt(np.clip(1 - u ** 2, 0, 1)) * (1 - narrow * 0.5 * u), u * length / 2], 1)
    profile[0, 0] = profile[-1, 0] = 0.0
    hue = rng.choice([0.1, 0.08, 0.12, 0.0])
    return P.lathe(profile, 36, False).colored(hsv(hue, rng.uniform(0.0, 0.3), rng.uniform(0.88, 1.0))), [length, narrow, hue]


def ball(rng: random.Random):
    segments, hue0 = rng.randint(4, 8), rng.random()
    body = P.sphere(0.5, 22, 40)
    palette = [hsv(hue0 + k * rng.uniform(0.14, 0.3), 0.8, 0.95) for k in range(segments)]
    return _paint(body, lambda p: np.array([palette[int(((a % 6.2832) / 6.2832) * segments) % segments] for a in np.arctan2(p[:, 2], p[:, 0])])), [segments / 8, hue0]


def moon(rng: random.Random):
    body = P.sphere(0.5, 24, 40)
    pos = body.pos.copy()
    craters = [(_unit(rng), rng.uniform(0.08, 0.22)) for _ in range(rng.randint(6, 12))]
    shade = np.ones(len(pos))
    for centre, size in craters:
        d = np.linalg.norm(pos / 0.5 - centre, axis=1)
        dent = np.clip(1 - d / size, 0, 1)
        pos *= (1 - 0.06 * dent ** 0.7)[:, None]
        shade -= 0.25 * dent
    out = Mesh(pos, body.idx, None, None)
    out.nrm = smooth_normals(out.pos, out.idx)
    tone = rng.uniform(0.75, 0.92)
    warm = rng.uniform(0.9, 1.0)
    out.col = np.stack([shade * tone * warm, shade * tone, shade * tone * 0.92, np.ones(len(pos))], 1).astype(np.float32)
    return out, [len(craters) / 12, tone, warm]


def _unit(rng: random.Random) -> np.ndarray:
    v = np.array([rng.gauss(0, 1) for _ in range(3)])
    return v / np.linalg.norm(v)


def earth(rng: random.Random):
    seed, level, ocean = rng.randrange(1000), rng.uniform(0.48, 0.58), rng.uniform(0.55, 0.62)
    body = P.sphere(0.5, 26, 44)

    def colour(p):
        n = _noise(p / 0.5, 1.6, seed) * 0.7 + _noise(p / 0.5, 4.0, seed + 1) * 0.3
        land = n > level
        pole = np.abs(p[:, 1]) > 0.44
        out = np.where(land[:, None], np.array(hsv(0.28, 0.6, 0.55)) + 0 * p[:, :1], np.array(hsv(ocean, 0.8, 0.85)) + 0 * p[:, :1])
        out = np.where(pole[:, None], np.array([0.95, 0.97, 1.0, 1.0]), out)
        return out
    return _paint(body, colour), [level, ocean]


def donut(rng: random.Random):
    big, small = rng.uniform(0.3, 0.36), rng.uniform(0.17, 0.22)
    ang = np.linspace(0, 2 * np.pi, 49)
    path = np.stack([big * np.cos(ang), np.zeros_like(ang), big * np.sin(ang)], 1)
    ring = P.tube(path, small, 20)
    ring = transform(ring, scale(1.0, rng.uniform(0.8, 1.0), 1.0))
    icing = hsv(rng.random(), rng.uniform(0.35, 0.7), 0.97)
    dough = hsv(0.09, 0.55, 0.85)
    sprinkles = [hsv(rng.random(), 0.8, 1.0) for _ in range(4)]
    seed = rng.randrange(1000)

    def colour(p):
        top = p[:, 1] > 0.02
        speck = _noise(p, 14.0, seed) > 0.8
        out = np.where(top[:, None], np.array(icing), np.array(dough))
        out = np.where((top & speck)[:, None], np.array(sprinkles[0]), out)
        return out
    return _paint(ring, colour), [big, small, icing[0]]


def ring_object(rng: random.Random):
    big, thick = rng.uniform(0.34, 0.42), rng.uniform(0.04, 0.065)
    ang = np.linspace(0, 2 * np.pi, 49)
    band = P.tube(np.stack([big * np.cos(ang), big * np.sin(ang), np.zeros_like(ang)], 1), thick, 14).colored(hsv(0.12, rng.uniform(0.5, 0.8), rng.uniform(0.85, 1.0)))
    gem = transform(P.superellipsoid(0.1, 0.12, 0.1, 1.6, 1.6, 9, 14).colored(hsv(rng.random(), rng.uniform(0.4, 0.9), 1.0)), translate(0, big + 0.07, 0))
    return merge([band, gem]), [big, thick]


def drum(rng: random.Random):
    r, h = rng.uniform(0.45, 0.55), rng.uniform(0.5, 0.75)
    body = P.lathe(np.array([[0.0, -h / 2], [r, -h / 2], [r, -h / 2 + 0.05], [r, h / 2 - 0.05], [r, h / 2], [0.0, h / 2]]), 40, False)
    hue = rng.random()
    body = _paint(body, lambda p: np.where((np.abs(p[:, 1]) > h / 2 - 0.02)[:, None], np.array([0.95, 0.93, 0.85, 1.0]), np.array(hsv(hue, 0.8, 0.85))))
    parts = [body]
    for y in (-h / 2, h / 2):
        a = np.linspace(0, 2 * np.pi, 41)
        parts.append(P.tube(np.stack([r * np.cos(a), np.full_like(a, y), r * np.sin(a)], 1), 0.025, 8).colored((0.8, 0.82, 0.86, 1.0)))
    for k in range(rng.randint(6, 9)):
        a0 = 2 * np.pi * k / 8
        parts.append(P.tube(np.array([[r * np.cos(a0), -h / 2, r * np.sin(a0)], [r * np.cos(a0 + 0.2), 0, r * np.sin(a0 + 0.2)], [r * np.cos(a0), h / 2, r * np.sin(a0)]]), 0.012, 6).colored((0.85, 0.85, 0.9, 1.0)))
    return merge(parts), [r, h, hue]


def vase(rng: random.Random):
    t = np.linspace(0, 1, 34)
    belly, neck, foot = rng.uniform(0.3, 0.5), rng.uniform(0.1, 0.2), rng.uniform(0.18, 0.3)
    radius = foot + (belly - foot) * np.sin(np.pi * np.clip(t * 1.4, 0, 1)) ** 1.2
    radius = np.where(t > 0.6, neck + (radius - neck) * np.clip((0.9 - t) / 0.3, 0, 1) + 0.05 * np.clip((t - 0.9) / 0.1, 0, 1), radius)
    profile = np.stack([np.maximum(radius, 0.04), t * rng.uniform(1.0, 1.3)], 1)
    profile[0, 0] = 0.0
    hue, bands = rng.random(), rng.randint(2, 6)
    body = P.lathe(profile, 36, True)
    return _paint(body, lambda p: np.where((np.sin(p[:, 1] * bands * 9) > 0.3)[:, None], np.array(hsv(hue + 0.5, 0.5, 0.95)), np.array(hsv(hue, 0.6, 0.85)))), [belly, neck, foot, hue, bands / 6]


def cake(rng: random.Random):
    tiers = rng.randint(1, 3)
    parts, y = [], 0.0
    hue, icing = rng.random(), rng.random()
    for k in range(tiers):
        r, h = 0.5 - 0.13 * k, rng.uniform(0.22, 0.3)
        body = P.lathe(np.array([[0.0, y], [r, y], [r, y + h], [0.0, y + h]]), 36, False)
        cake_c, ice_c = hsv(hue + 0.02 * k, 0.5, 0.85), hsv(icing + 0.08 * k, 0.4, 0.98)
        parts.append(_paint(body, lambda p, y0=y, hh=h, cc=cake_c, ic=ice_c: np.where((p[:, 1] > y0 + hh - 0.05)[:, None], np.array(ic), np.array(cc))))
        y += h
    for k in range(rng.randint(1, 4)):
        x = rng.uniform(-0.12, 0.12) if tiers > 1 else (k - 1.5) * 0.14
        parts.append(transform(P.capsule(0.02, 0.12).colored(hsv(rng.random(), 0.6, 1.0)), translate(x, y + 0.08, rng.uniform(-0.05, 0.05))))
        parts.append(transform(P.sphere(0.03, 8, 10).colored(hsv(0.12, 0.8, 1.0)), translate(x, y + 0.17, 0.0)))
    return merge(parts), [tiers / 3, hue, icing]


def banana(rng: random.Random):
    curve, length = rng.uniform(1.15, 1.5), rng.uniform(0.52, 0.66)
    t = np.linspace(0, 1, 26)
    a = (t - 0.5) * curve * 1.8
    path = np.stack([np.sin(a) * length * 0.55, (1 - np.cos(a)) * length * 0.9, np.zeros_like(t)], 1)
    body = P.tube(path, lambda u: 0.13 * (0.35 + np.sin(np.pi * np.clip(u, 0.0, 1.0)) ** 0.5 * 0.65), 6)
    hue = rng.uniform(0.13, 0.17)
    tip = np.abs(body.pos[:, 0]) > 0.9 * np.abs(body.pos[:, 0]).max()   # only the very ends are brown
    return _paint(body, lambda p: np.where(tip[:, None], np.array(hsv(0.08, 0.6, 0.35)), np.array(hsv(hue, 0.85, 0.97)))), [curve, length, hue]


def grapes(rng: random.Random):
    rows, hue = rng.randint(3, 5), rng.choice([0.78, 0.74, 0.25, 0.3])
    parts = []
    for r in range(rows):
        for c in range(rows - r):
            x = (c - (rows - r - 1) / 2) * 0.2 + rng.uniform(-0.02, 0.02)
            y = r * 0.17 - rows * 0.08
            parts.append(transform(P.sphere(0.11, 12, 18).colored(hsv(hue + rng.uniform(-0.02, 0.02), rng.uniform(0.45, 0.8), rng.uniform(0.5, 0.8))), translate(x, y, rng.uniform(-0.03, 0.03))))
    parts.append(_stem(rng, 0.2, rows * 0.08, hsv(0.08, 0.6, 0.3), 0.05))
    return merge(parts), [rows / 5, hue]


def watermelon(rng: random.Random):
    w, bands, hue = rng.uniform(1.1, 1.4), rng.randint(7, 12), rng.uniform(0.28, 0.34)
    body = P.superellipsoid(0.5 * w, 0.42, 0.42, 1.0, 1.0, 21, 40)
    angle = np.arctan2(body.pos[:, 2], body.pos[:, 1])
    return _paint(body, lambda p: np.where((np.sin(np.arctan2(p[:, 2], p[:, 1]) * bands) > 0)[:, None], np.array(hsv(hue, 0.7, 0.35)), np.array(hsv(hue - 0.03, 0.6, 0.6)))), [w, bands / 12, hue]


def strawberry(rng: random.Random):
    w, h = rng.uniform(0.8, 1.0), rng.uniform(0.95, 1.2)
    t = np.linspace(0, 1, 26)
    profile = np.stack([0.5 * w * np.sin(np.pi * t ** 0.65) * (1 - 0.25 * t), (t - 0.5) * h], 1)
    profile[0, 0] = 0.0
    profile[-1, 0] = 0.0
    body = P.lathe(profile, 32, False)
    seed = rng.randrange(1000)
    base = hsv(rng.choice([0.0, 0.98]), rng.uniform(0.8, 0.95), rng.uniform(0.8, 0.95))
    body = _paint(body, lambda p: np.where((_noise(p, 16.0, seed) > 0.82)[:, None], np.array(hsv(0.14, 0.6, 1.0)), np.array(base)))
    parts = [body]
    for k in range(rng.randint(5, 8)):
        parts.append(transform(_leaf(0.24, 0.07, hsv(0.3, 0.7, 0.5), (0, h / 2 - 0.03, 0), 12 + rng.uniform(-6, 6)), rot("y", k * 360 / 6 + rng.uniform(-10, 10))))
    return merge(parts), [w, h, base[0]]


GENERATORS: dict[str, Callable[[random.Random], tuple[Mesh, list[float]]]] = {
    "apple": apple, "orange": orange, "lemon": lemon, "tomato": tomato, "pumpkin": pumpkin, "egg": egg, "ball": ball, "moon": moon, "earth": earth,
    "donut": donut, "ring": ring_object, "drum": drum, "vase": vase, "cake": cake, "banana": banana, "grapes": grapes, "watermelon": watermelon,
    "strawberry": strawberry,
}


def has_generator(word: str) -> bool:
    return word.casefold() in GENERATORS


def object_vector(params: list[float]) -> np.ndarray:
    v = np.zeros(GENOME_DIM, np.float32)
    v[: min(len(params), GENOME_DIM)] = params[:GENOME_DIM]
    return v


def silhouette_hash(mesh: Mesh) -> int:
    """64-bit dHash of the object's front-view thumbnail: vertices splatted into a grid, shaded by colour and normal."""
    from scipy import ndimage

    from .shapes import dhash_gray

    pos = mesh.pos
    lo, hi = pos.min(0), pos.max(0)
    span = max(hi[0] - lo[0], hi[1] - lo[1], 1e-6)
    grid = np.zeros((64, 64), np.float32)
    ix = ((pos[:, 0] - (lo[0] + hi[0]) / 2) / span * 60 + 32).astype(int).clip(0, 63)
    iy = (63 - ((pos[:, 1] - (lo[1] + hi[1]) / 2) / span * 60 + 32).astype(int)).clip(0, 63)
    colour = mesh.colors()[:, :3]
    luminance = 0.299 * colour[:, 0] + 0.587 * colour[:, 1] + 0.114 * colour[:, 2]
    shade = (np.abs(mesh.with_normals().nrm[:, 2]) * 0.4 + 0.6) * (0.2 + 0.8 * luminance)
    front = pos[:, 2] >= np.median(pos[:, 2])
    for x, y, v in zip(ix[front], iy[front], shade[front]):
        grid[y, x] = max(grid[y, x], v)
    grid = ndimage.grey_dilation(grid, size=3)
    return dhash_gray(grid * 255)


MAX_IDENTITY_TRIES = 8


def build_checked(registry, rng: random.Random, word: str):
    """Build one candidate that passes the identity rules, redrawing up to MAX_IDENTITY_TRIES times. None if it never does."""
    from . import identity

    fn = GENERATORS[word]
    stats = registry.identity.setdefault(word, [0, 0])   # [builds, failed builds]
    for _ in range(MAX_IDENTITY_TRIES):
        out = fn(rng)
        mesh, params = out[0], out[1]
        parts = out[2] if len(out) > 2 else None
        stats[0] += 1
        if not identity.check(word, mesh, parts):
            return mesh, params
        stats[1] += 1
    return None


OBJECT_CANDIDATES = 8


def draw_object(registry, rng: random.Random, word: str, threshold: float = 0.2):
    """A generated object that passes its identity rules, looks like the TYPICAL version of the word, and differs from the
    builds of the last few videos.

    Novelty is deliberately not pushed to the extreme: among several identity-passing builds the one closest to the word's
    typical proportions wins, as long as it is not a near copy of a recent build. Returns (Drawn, mesh), or None when the word
    has no generator or no build ever passes its identity check (the caller then uses the stored picture)."""
    from . import approval
    from .registry import Drawn

    key = word.casefold()
    if key not in GENERATORS or not approval.enabled(key):
        return None   # no generator, or one still waiting for the owner's approval: the stored picture is used and counted
    candidates = []
    for _ in range(OBJECT_CANDIDATES):
        built = build_checked(registry, rng, key)
        if built is None:
            continue
        mesh, params = built
        n_shape = len(params)
        # Only a light surface variation: strong blotches and tint shifts made fruit look rotten or the wrong colour.
        freq, amp, seed, shift = rng.uniform(1.5, 4.0), rng.uniform(0.02, 0.07), rng.randrange(10000), rng.uniform(-0.015, 0.015)
        colours = mesh.colors().copy()
        blotch = 1.0 + amp * (_noise(mesh.pos, freq, seed) * 2 - 1)
        colours[:, :3] = np.clip(colours[:, :3] * blotch[:, None] + shift, 0, 1)
        mesh.col = colours
        vec = object_vector(list(params) + [freq / 5, amp * 3, seed / 10000, shift * 8])
        candidates.append((vec, silhouette_hash(mesh), np.round(vec, 4).tobytes(), mesh))
    if not candidates:
        return None
    vectors = np.stack([c[0] for c in candidates])
    shape_dims = max(1, min(n_shape, GENOME_DIM))
    # Each column is scaled by its spread, so one wide-ranging column (a hue that wraps from 0.99 to 0.01) cannot drown out
    # the proportions that make the object recognisable.
    shape = vectors[:, :shape_dims]
    centre = np.median(shape, axis=0)
    spread = np.maximum(np.median(np.abs(shape - centre), axis=0), 1e-3)
    typicality = np.linalg.norm(np.minimum(np.abs(shape - centre) / spread, 4.0), axis=1)
    store = registry.kind(f"object:{key}", GENOME_DIM)
    fresh = [i for i, (vec, dh, exact, _m) in enumerate(candidates)
             if exact not in store.exact and store.min_distance(vec) >= threshold * 0.5]
    pool = fresh or list(range(len(candidates)))
    best = min(pool, key=lambda i: typicality[i])
    vec, dh, exact, mesh = candidates[best]
    registry._add(store, vec, dh, exact)
    if not fresh:
        registry.repeats[f"object:{key}"] = registry.repeats.get(f"object:{key}", 0) + 1
    drawn = Drawn(mesh, vec, dh, len(candidates), 0 if fresh else 1, False, store.min_distance(vec))
    return drawn, _balanced(mesh)


class _IdentityFailure(Exception):
    pass


from . import batches  # noqa: E402,F401  (registers the batch generators)
from . import batch2  # noqa: E402,F401
from . import batch3  # noqa: E402,F401
from . import animals  # noqa: E402

GENERATORS.update(animals.ANIMALS)   # v3-style animals replace the first toy animals
from . import batch4  # noqa: E402,F401
from . import batch5  # noqa: E402,F401
