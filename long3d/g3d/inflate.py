"""png_inflate: turn any RGBA picture (or a drawn mask) into a puffy 3D toy.

Pipeline: alpha contour -> boundary + interior points -> Delaunay triangulation -> distance-field height with a
quarter-circle bevelled rim -> front and back surfaces joined at the contour -> vertex colours sampled from the picture.
"""
from __future__ import annotations

from dataclasses import dataclass
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, sparse

from ..creative import P, Sampler
from . import primitives
from .mesh import Mesh, merge, smooth_normals, transform
from .xform import compose, scale, translate

WORK_RES = 300  # longest side of the working bitmap, in pixels


@dataclass(frozen=True)
class InflateParams:
    thickness: float      # half-depth as a fraction of the object height
    rim: float            # bevel radius as a fraction of the thickest distance-to-edge
    dome: float           # extra puffiness towards the middle
    back: float           # back surface depth relative to the front (1 = symmetric)
    outline: float        # darkening of the rim (0..1)
    hue_shift: float      # fraction of a full hue turn
    gradient: float       # top-light / bottom-dark tint strength
    noise_amp: float      # micro surface noise, fraction of the object height
    noise_freq: float
    eyes: bool
    pattern: str


PATTERN_CHOICES = ["solid", "solid", "gradient", "stripes", "dots", "speckle"]


def sample_inflate(seed: int, eyes: bool | None = None) -> InflateParams:
    s = Sampler(seed)
    return InflateParams(
        thickness=float(s.get(P("thickness", 0.10, 0.30))),
        rim=float(s.get(P("rim", 0.35, 0.9))),
        dome=float(s.get(P("dome", 0.0, 0.6))),
        back=float(s.get(P("back", 0.55, 1.0))),
        outline=float(s.get(P("outline", 0.0, 0.45))),
        hue_shift=float(s.get(P("hue_shift", -0.06, 0.06))),
        gradient=float(s.get(P("gradient", 0.0, 0.3))),
        noise_amp=float(s.get(P("noise_amp", 0.0, 0.012))),
        noise_freq=float(s.get(P("noise_freq", 4.0, 12.0))),
        eyes=bool(s.get(P("eyes", choices=[True, False]))) if eyes is None else eyes,
        pattern=str(s.get(P("pattern", choices=PATTERN_CHOICES))),
    )


def _prepare(rgba: np.ndarray, res: int = WORK_RES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Crop to the opaque area, scale to WORK_RES, and bleed colour into transparent pixels."""
    alpha = rgba[..., 3] >= 128
    ys, xs = np.where(alpha)
    if len(ys) == 0:
        raise ValueError("picture has no opaque pixels")
    crop = rgba[max(0, ys.min() - 2): ys.max() + 3, max(0, xs.min() - 2): xs.max() + 3]
    h, w = crop.shape[:2]
    factor = res / max(h, w)
    image = Image.fromarray(crop).resize((max(8, round(w * factor)), max(8, round(h * factor))), Image.LANCZOS)
    small = np.asarray(image, dtype=np.float32) / 255.0
    pad = np.pad(small, ((3, 3), (3, 3), (0, 0)))
    mask = ndimage.binary_closing(pad[..., 3] >= 0.4, structure=np.ones((3, 3)), iterations=3)  # seal pin-holes in translucent parts
    pad[..., 3] = np.where(mask, np.maximum(pad[..., 3], 0.95), pad[..., 3])
    _, (iy, ix) = ndimage.distance_transform_edt(~mask, return_indices=True)
    rgb = pad[..., :3][iy, ix]
    return mask, rgb, pad[..., 3]


def inflate_image(rgba: np.ndarray, p: InflateParams, seed: int = 0, height: float = 1.0, res: int = WORK_RES) -> Mesh:
    """Inflate an (H, W, 4) uint8 picture into a toy of the given height, centred on the origin, facing +Z.

    A pixel grid is lifted by a distance-field profile (quarter-circle rim, optional dome). Each vertex carries the
    smoothed alpha of the picture; the shader discards alpha < 0.5, so the silhouette is the picture's own smooth
    outline and front and back meet at it. Thin parts and holes need no special handling.
    """
    mask, rgb, alpha_map = _prepare(rgba, res)
    rows, cols = mask.shape
    soft = ndimage.gaussian_filter(alpha_map, 0.4)
    edt = ndimage.distance_transform_edt(soft >= 0.5)  # thin parts keep their original alpha
    dmax = float(edt.max())
    if dmax < 2.0:
        raise ValueError("picture is too thin to inflate")
    rim_r = max(2.0, p.rim * dmax)
    d = np.clip(ndimage.gaussian_filter(edt, 0.8) - 0.5, 0, None)
    profile = np.sqrt(1 - (1 - np.clip(d / rim_r, 0, 1)) ** 2) * (1 + p.dome * d / dmax)
    profile = ndimage.gaussian_filter(profile, 0.7) * (d > 0)
    unit = height / rows
    z = profile / max(float(profile.max()), 1e-6) * p.thickness * height
    keep = ndimage.binary_dilation(soft > 0.02, iterations=2)
    vid = -np.ones((rows, cols), np.int64)
    vid[keep] = np.arange(int(keep.sum()))
    yy, xx = np.nonzero(keep)
    x = (xx - cols / 2) * unit
    y = (rows / 2 - yy) * unit
    zf = z[yy, xx]
    quad = keep[:-1, :-1] & keep[:-1, 1:] & keep[1:, :-1] & keep[1:, 1:]
    r0, c0 = np.nonzero(quad)
    a_, b_, c_, d_ = vid[r0, c0], vid[r0, c0 + 1], vid[r1 := r0 + 1, c0], vid[r1, c0 + 1]
    front = np.concatenate([np.stack([a_, c_, b_], 1), np.stack([b_, c_, d_], 1)])
    count = int(keep.sum())
    verts = np.concatenate([np.stack([x, y, zf], 1), np.stack([x, y, -zf * p.back], 1)]).astype(np.float32)
    idx = np.concatenate([front, front[:, [0, 2, 1]] + count]).astype(np.uint32)
    base = rgb[yy, xx]
    unit_d = np.clip(d[yy, xx] / rim_r, 0, 1)
    base = np.clip(base * (1.0 + p.gradient * (y / height * 2))[:, None] * (1 - p.outline * (1 - unit_d[:, None]) ** 2), 0, 1)
    if abs(p.hue_shift) > 1e-6:
        base = np.array([colorsys.hsv_to_rgb((h + p.hue_shift) % 1.0, s_, v) for h, s_, v in (colorsys.rgb_to_hsv(*c) for c in base)])
    alpha = soft[yy, xx][:, None]
    col = np.concatenate([np.concatenate([base, alpha], 1)] * 2).astype(np.float32)
    mesh = Mesh(verts, idx, smooth_normals(verts, idx), col)
    if p.noise_amp > 0:
        mesh = primitives.noise_displace(mesh, p.noise_freq / height, p.noise_amp * height, seed)
    lo, hi = mesh.bbox()
    mesh.anchors["top"] = np.array([0.0, hi[1], 0.0], np.float32)
    mesh.anchors["front_z"] = np.array([0.0, 0.0, float(hi[2])], np.float32)
    if p.eyes:
        mesh = add_googly_eyes(mesh, seed)
    return mesh


def laplacian_smooth(pos: np.ndarray, idx: np.ndarray, iterations: int, strength: float) -> np.ndarray:
    """Move every vertex part of the way towards the mean of its neighbours; removes contour stair-steps."""
    n = len(pos)
    edges = np.concatenate([idx[:, [0, 1]], idx[:, [1, 2]], idx[:, [2, 0]]])
    edges = np.concatenate([edges, edges[:, ::-1]])
    adjacency = sparse.coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    adjacency.data[:] = 1.0
    degree = np.asarray(adjacency.sum(axis=1)).ravel()
    out = pos.astype(np.float64)
    for _ in range(iterations):
        mean = (adjacency @ out) / np.maximum(degree, 1)[:, None]
        out = np.where(degree[:, None] > 0, out + strength * (mean - out), out)
    return out.astype(np.float32)


def add_googly_eyes(mesh: Mesh, seed: int) -> Mesh:
    """Two white eyes with dark pupils on the front surface, in the upper part of the shape."""
    rng = np.random.default_rng(seed + 17)
    lo, hi = mesh.bbox()
    width, height = hi[0] - lo[0], hi[1] - lo[1]
    size = float(rng.uniform(0.06, 0.1)) * height
    spread = float(rng.uniform(0.14, 0.24)) * width
    ey = hi[1] - float(rng.uniform(0.25, 0.4)) * height
    parts = [mesh]
    for sign in (-1, 1):
        ex = sign * spread
        near = mesh.pos[(np.abs(mesh.pos[:, 0] - ex) < size) & (np.abs(mesh.pos[:, 1] - ey) < size) & (mesh.pos[:, 2] > 0)]
        ez = float(near[:, 2].max()) if len(near) else float(hi[2]) * 0.6
        white = transform(primitives.sphere(1.0, 10, 14).colored((1, 1, 1)), compose(translate(ex, ey, ez), scale(size, size, size * 0.8)))
        pupil = transform(primitives.sphere(1.0, 8, 10).colored((0.05, 0.05, 0.08)), compose(translate(ex + sign * -0.1 * size, ey - 0.05 * size, ez + size * 0.55), scale(size * 0.5)))
        parts += [white, pupil]
    out = merge(parts)
    out.anchors.update(mesh.anchors)
    return out


def load_picture(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGBA"))


def find_font(project_root: Path | None = None) -> Path:
    """An OFL font from fonts/ if present, otherwise DejaVu Sans Bold (runner) or Arial Bold (Windows)."""
    candidates: list[Path] = []
    if project_root is not None:
        candidates += sorted((project_root / "fonts").glob("*.ttf")) + sorted((project_root / "fonts").glob("*.otf"))
    candidates += [Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"), Path("C:/Windows/Fonts/arialbd.ttf")]
    for path in candidates:
        if path.exists():
            return path
    raise RuntimeError("no font found for 3D letters")


def letter_picture(char: str, font: Path, colour: tuple[int, int, int], size: int = 600) -> np.ndarray:
    """A solid-colour RGBA bitmap of one letter, used as the shape that gets inflated."""
    image = Image.new("RGBA", (size * 2, size * 2), (0, 0, 0, 0))
    ImageDraw.Draw(image).text((size, size), char, font=ImageFont.truetype(str(font), size), fill=(*colour, 255), anchor="mm")
    return np.asarray(image)


def letter_is_legible(mesh: Mesh) -> bool:
    """A letter needs a sane aspect ratio and real thickness, or it collapses into a blob or a sliver."""
    size = mesh.size()
    return bool(0.25 < size[0] / size[1] < 1.6 and size[2] > 0.08 * size[1] and mesh.n_triangles > 200)
