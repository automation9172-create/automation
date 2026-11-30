"""Small building blocks shared by the object generators: parts placed with a transform, limbs, discs, wheels, spots."""
from __future__ import annotations

import colorsys
import random

import numpy as np

from ..g3d import primitives as P
from ..g3d.mesh import Mesh, merge, smooth_normals, transform
from ..g3d.xform import compose, rot, scale, translate

Colour = tuple[float, float, float, float]


def hsv(h: float, s: float, v: float) -> Colour:
    r, g, b = colorsys.hsv_to_rgb(h % 1.0, min(1, max(0, s)), min(1, max(0, v)))
    return (r, g, b, 1.0)


def place(mesh: Mesh, pos=(0, 0, 0), rotation=(0, 0, 0), size=(1, 1, 1)) -> Mesh:
    """Scale, then rotate about x, y, z (degrees), then move."""
    s = size if isinstance(size, tuple) else (size, size, size)
    return transform(mesh, compose(translate(*pos), rot("y", rotation[1]), rot("x", rotation[0]), rot("z", rotation[2]), scale(*s)))


def ellipsoid(radii, colour: Colour, pos=(0, 0, 0), rotation=(0, 0, 0), sharp: float = 1.0, detail: int = 14) -> Mesh:
    return place(P.superellipsoid(radii[0], radii[1], radii[2], sharp, sharp, detail, detail * 2).colored(colour), pos, rotation)


def ball(radius: float, colour: Colour, pos=(0, 0, 0), detail: int = 12) -> Mesh:
    return place(P.sphere(radius, detail, detail * 2).colored(colour), pos)


def box(size, colour: Colour, pos=(0, 0, 0), rotation=(0, 0, 0), roundness: float = 0.25) -> Mesh:
    return place(P.rounded_box(size[0], size[1], size[2], roundness, 14).colored(colour), pos, rotation)


def disc(radius: float, thickness: float, colour: Colour, pos=(0, 0, 0), rotation=(0, 0, 0), segments: int = 28) -> Mesh:
    """A flat cylinder whose axis is y before rotation."""
    profile = np.array([[0.0, -thickness / 2], [radius, -thickness / 2], [radius, thickness / 2], [0.0, thickness / 2]])
    return place(P.lathe(profile, segments, False).colored(colour), pos, rotation)


def cone(radius: float, height: float, colour: Colour, pos=(0, 0, 0), rotation=(0, 0, 0), segments: int = 20) -> Mesh:
    """Apex up (y) before rotation; the base sits at y = 0."""
    profile = np.array([[0.0, 0.0], [radius, 0.0], [0.0, height]])
    return place(P.lathe(profile, segments, False).colored(colour), pos, rotation)


def limb(points, radius, colour: Colour, segments: int = 10) -> Mesh:
    """A tube through the given points; radius is a number or a function of 0..1 along the limb."""
    return P.tube(np.asarray(points, np.float64), radius, segments).colored(colour)


def wheel(radius: float, width: float, tyre: Colour, hub: Colour, pos, axis: str = "z") -> Mesh:
    tyre_mesh = disc(radius, width, tyre, rotation=(90, 0, 0) if axis == "z" else (0, 0, 90))
    hub_mesh = disc(radius * 0.55, width * 1.1, hub, rotation=(90, 0, 0) if axis == "z" else (0, 0, 90))
    return place(merge([tyre_mesh, hub_mesh]), pos)


def spots(mesh: Mesh, colour_a: Colour, colour_b: Colour, rng: random.Random, freq: float = 4.0, cut: float = 0.62) -> Mesh:
    """Blotches (giraffe, cow, leopard): vertices whose noise value passes ``cut`` take colour_b."""
    seed = rng.randrange(10000)
    value = P.value_noise3(mesh.pos * freq, seed) * 0.5 + 0.5
    mesh.col = np.where((value > cut)[:, None], np.array(colour_b), np.array(colour_a)).astype(np.float32)
    return mesh


def stripes(mesh: Mesh, colour_a: Colour, colour_b: Colour, count: float, axis: int = 0, phase: float = 0.0, width: float = 0.5) -> Mesh:
    """Stripes across an axis (bee, tiger, zebra)."""
    coordinate = mesh.pos[:, axis]
    span = max(float(coordinate.max() - coordinate.min()), 1e-6)
    band = np.sin((coordinate - coordinate.min()) / span * count * 2 * np.pi + phase) > (1 - 2 * width)
    mesh.col = np.where(band[:, None], np.array(colour_b), np.array(colour_a)).astype(np.float32)
    return mesh


def shade_by_height(mesh: Mesh, top: Colour, bottom: Colour, split: float | None = None) -> Mesh:
    y = mesh.pos[:, 1]
    cut = float(np.median(y)) if split is None else split
    mesh.col = np.where((y > cut)[:, None], np.array(top), np.array(bottom)).astype(np.float32)
    return mesh


def bend_up(mesh: Mesh, amount: float) -> Mesh:
    """Curve a mesh along x (used for horns, tails, bananas): y grows with x squared."""
    pos = mesh.pos.copy()
    pos[:, 1] += amount * pos[:, 0] ** 2
    out = Mesh(pos, mesh.idx.copy(), None, None if mesh.col is None else mesh.col.copy())
    out.nrm = smooth_normals(out.pos, out.idx)
    return out
