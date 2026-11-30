"""Builds the visual elements of a scene in strict mode: generated objects, icons and ambient shapes, all registered."""
from __future__ import annotations

from pathlib import Path
import random

from ..g3d.inflate import InflateParams, add_googly_eyes, inflate_image, sample_inflate
from ..g3d.mesh import Mesh
from .gateway import load_stored_picture
from .objects import draw_object
from .registry import VideoReport, VisualRegistry
from .shapes import FAMILIES, draw_shape, material_for

ICON_FAMILIES = list(FAMILIES)
AMBIENT_FAMILIES = list(FAMILIES)
ICON_PARAMS = InflateParams(0.25, 0.8, 0.2, 0.8, 0.0, 0.0, 0.0, 0.004, 5.0, False, "solid")   # colours come from the icon's own layers


def object_mesh(registry: VisualRegistry, report: VideoReport, rng: random.Random, word: str, picture: Path, seed: int, eyes: bool) -> tuple[Mesh, bool]:
    """(mesh, generated). A generated object when the word has a generator, otherwise the stored picture as a counted repeat."""
    key = word.casefold().replace(" ", "_")
    got = draw_object(registry, rng, key)
    if got is not None:
        drawn, mesh = got
        report.add(drawn)
        report.generated_objects += 1
        return (add_googly_eyes(mesh, seed) if eyes else mesh), True
    from . import approval

    why = approval.reason_blocked(key) or ("no generator" if key not in GENERATORS else "identity check failed")
    report.notes.append(f"{key}: {why}")
    pic = load_stored_picture(picture, f"{key}: {why}", report)
    return inflate_image(pic, sample_inflate(seed, eyes=eyes), seed, 1.0), False


def icon_mesh(registry: VisualRegistry, report: VideoReport, rng: random.Random, family: str, seed: int, res: int = 64):
    """(mesh, material): a shape plus the surface style that is part of its genome and of its registered thumbnail."""
    drawn, picture, genome = draw_shape(registry, rng, family)
    report.add(drawn)
    return inflate_image(picture, ICON_PARAMS, seed, 1.0, res=res), material_for(genome)


def ambient_meshes(registry: VisualRegistry, report: VideoReport, rng: random.Random, seed: int, count: int = 3) -> list[tuple[Mesh, object]]:
    """One fresh shape per ambient family for this video."""
    families = rng.sample(AMBIENT_FAMILIES, count)
    assert all(f in FAMILIES for f in families)
    return [icon_mesh(registry, report, rng, family, seed + i) for i, family in enumerate(families)]
