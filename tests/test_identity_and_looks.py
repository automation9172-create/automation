import random
from pathlib import Path

import numpy as np
import pytest

from long3d.strict import identity
from long3d.strict.animals import ANIMALS, SPECIES
from long3d.strict.look import available_fonts, draw_letter, draw_stage, letter_rgba, stage_vector
from long3d.strict.objects import GENERATORS, build_checked, draw_object
from long3d.strict.registry import ROLLING_WINDOWS, ROLLING_WINDOW, VisualRegistry
from long3d.strict.shapes import FAMILIES, PATTERNS, SYMBOLS, draw_shape, sample_genome

FONTS = available_fonts()


def test_icons_are_built_from_layers():
    assert len(FAMILIES) >= 25 and len(PATTERNS) >= 8 and len(SYMBOLS) >= 9
    rng = random.Random(1)
    genomes = [sample_genome(rng) for _ in range(300)]
    assert len({g.family for g in genomes}) == len(FAMILIES)
    assert len({g.pattern for g in genomes}) == len(PATTERNS) and len({g.symbol for g in genomes}) == len(SYMBOLS)


def test_icons_and_objects_use_rolling_windows():
    reg = VisualRegistry()
    rng = random.Random(2)
    reg.begin_video()
    first = draw_shape(reg, rng, "star")[0]
    store = reg.kinds["shape:star"]
    assert len(store) == 1
    for _ in range(ROLLING_WINDOW + 1):
        reg.begin_video()
    assert len(store) == 0, "icons older than the window must stop counting"
    obj = draw_object(reg, rng, "pumpkin")
    assert reg.count("object:pumpkin") == 1
    for _ in range(ROLLING_WINDOWS["object:"] + 1):
        reg.begin_video()
    assert reg.count("object:pumpkin") == 0, "only recent objects count, so the typical look is never used up"
    assert first.dhash != 0 and obj is not None


def test_rolling_icons_survive_a_save_and_load(tmp_path):
    reg = VisualRegistry(tmp_path / "r.npz")
    rng = random.Random(3)
    reg.begin_video()
    for _ in range(10):
        draw_shape(reg, rng, "heart")
    reg.save()
    loaded = VisualRegistry(tmp_path / "r.npz")
    assert loaded.video == 1 and loaded.count("shape:heart") == 10


def test_every_animal_has_named_parts_and_passes_identity():
    rng = random.Random(4)
    for word in ("dog", "cat", "horse", "giraffe", "goat", "lion", "tiger", "zebra", "rabbit", "monkey", "elephant", "yak", "unicorn"):
        passed = 0
        for _ in range(8):
            mesh, _params, parts = ANIMALS[word](rng)
            passed += not identity.check(word, mesh, parts)
        assert passed >= 7, (word, passed)
    assert len(SPECIES) >= 13


def test_legs_have_real_thickness_and_proper_proportions():
    rng = random.Random(5)
    for word in ("dog", "horse", "giraffe", "goat", "cat"):
        _mesh, _p, parts = ANIMALS[word](rng)
        stats = identity.part_stats(parts)
        assert stats["leg"]["count"] == 4 and stats["leg"]["size"][0] >= 0.07
        assert 0.3 <= stats["leg"]["size"][1] / stats["body"]["size"][1] <= 4.0


def test_a_build_that_fails_identity_is_never_returned(monkeypatch):
    reg = VisualRegistry()
    rng = random.Random(6)
    monkeypatch.setitem(GENERATORS, "dog", lambda r: (GENERATORS["pumpkin"](r)[0], [0.0], [("body", GENERATORS["pumpkin"](r)[0])]))   # no legs, ears, head
    assert build_checked(reg, rng, "dog") is None
    assert draw_object(reg, rng, "dog") is None            # the caller then uses the stored picture and counts a repeat
    assert reg.identity["dog"][1] >= 8


def test_identity_rules_catch_missing_and_extra_parts():
    mesh, _p, parts = ANIMALS["dog"](random.Random(7))
    assert not identity.check("dog", mesh, parts)
    assert identity.check("dog", mesh, [p for p in parts if p[0] != "ear"])
    assert identity.check("dog", mesh, parts + [("trunk", parts[0][1])])


def test_letters_are_layered_and_registered_against_all_earlier():
    reg = VisualRegistry()
    rng = random.Random(8)
    looks = [draw_letter(reg, rng, "B", FONTS)[1] for _ in range(40)]
    assert reg.count("letter:B") == 40 and len({(l["pattern"], l["font"]) for l in looks}) > 10
    picture = letter_rgba("B", FONTS[0], looks[0], 128)
    assert picture.shape == (128, 128, 4) and picture[..., 3].max() == 255
    assert len({tuple(p) for p in picture[picture[..., 3] > 200][:, :3]}) > 1, "letters carry layered colours, not one flat colour"


def test_stage_is_registered_and_differs():
    reg = VisualRegistry()
    rng = random.Random(9)
    seeds = [draw_stage(reg, rng)[1] for _ in range(30)]
    assert len(set(seeds)) == 30 and reg.count("stage") == 30
    assert stage_vector.__name__ == "stage_vector"
