from pathlib import Path
import os
import random
import re

import numpy as np
import pytest

from long3d.strict import footage
from long3d.strict.gateway import load_stored_picture
from long3d.strict.objects import GENERATORS, draw_object, has_generator
from long3d.strict.registry import HAMMING_MIN, VideoReport, VisualRegistry, hamming64
from long3d.strict.shapes import FAMILIES, build, draw_shape, sample_genome

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = [r"Image\.open\(", r"load_picture", r"imread", r"\.(png|jpe?g|svg|gif|webp)[\"']"]
ALLOWED_LOADERS = {"long3d/strict/gateway.py"}


# (a) static scan: no render-path code may load a stored image for visuals, except the audited gateway
def test_no_module_loads_stored_images_outside_the_gateway():
    offenders = []
    for path in sorted((ROOT / "long3d").rglob("*.py")):
        relative = path.relative_to(ROOT).as_posix()
        if relative in ALLOWED_LOADERS:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("#")[0]
            if any(re.search(pattern, code) for pattern in FORBIDDEN):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "stored images may only be loaded through long3d/strict/gateway.py:\n" + "\n".join(offenders)


def test_gateway_reports_every_stored_picture(tmp_path):
    from PIL import Image
    Image.new("RGBA", (8, 8), (255, 0, 0, 255)).save(tmp_path / "x.png")
    report = VideoReport()
    load_stored_picture(tmp_path / "x.png", "no generator", report)
    assert report.stored_pictures == 1 and "no generator" in report.notes[0]


# (2) registry rules
def make_const(vec, value, key=b"k"):
    return lambda rng: (np.asarray(vec, np.float32), value, key, "payload")


def test_exact_genome_and_near_hash_are_never_accepted_twice():
    reg = VisualRegistry()
    rng = random.Random(1)
    first = reg.draw("t", lambda r: (np.array([0.0, 0.0], np.float32), 0b1010, b"a", 1), rng, 0.1)
    assert not first.repeat_fallback and reg.count("t") == 1
    again = reg.draw("t", lambda r: (np.array([5.0, 5.0], np.float32), 0b1010, b"b", 2), rng, 0.1)   # same hash
    assert again.repeat_fallback
    near = reg.draw("t", lambda r: (np.array([9.0, 9.0], np.float32), 0b1010 ^ 0b1111, b"c", 3), rng, 0.1)   # 4 bits apart
    assert near.repeat_fallback
    far = reg.draw("t", lambda r: (np.array([7.0, 7.0], np.float32), 0b1010 ^ 0b11111, b"d", 4), rng, 0.1)   # 5 bits apart
    assert not far.repeat_fallback and hamming64(0b1010, 0b1010 ^ 0b11111) == HAMMING_MIN


def test_threshold_is_relaxed_in_three_logged_steps_before_a_repeat():
    for gap, expected_step in ((1.2, 0), (0.6, 1), (0.3, 2), (0.12, 3)):
        reg = VisualRegistry()
        rng = random.Random(2)
        reg.draw("t", lambda r: (np.array([0.0], np.float32), 1 << 40, b"a", 0), rng, 1.0)
        got = reg.draw("t", lambda r, g=gap: (np.array([g], np.float32), 0xFF << 20, b"b", 0), rng, 1.0, record=False)
        assert got.relaxations == expected_step and not got.repeat_fallback
    nothing = VisualRegistry()
    nothing.draw("t", lambda r: (np.array([0.0], np.float32), 1 << 40, b"a", 0), random.Random(1), 1.0)
    last = nothing.draw("t", lambda r: (np.array([0.01], np.float32), 0xFF << 20, b"c", 0), random.Random(1), 1.0, record=False)
    assert last.repeat_fallback and last.relaxations == 3


def test_comparison_is_against_all_earlier_elements_not_only_recent_ones():
    reg = VisualRegistry()
    rng = random.Random(3)
    target = np.array([1.0, 1.0], np.float32)
    reg.draw("t", lambda r: (target, 1 << 50, b"first", 0), rng, 0.01)
    for i in range(3200):   # push the first element out of any "last N" window and into the bulk tree
        reg.draw("t", lambda r, i=i: (np.array([100 + i, 100.0], np.float32), (i + 5) << 13, b"n%d" % i, 0), rng, 0.01)
    clone = reg.draw("t", lambda r: (np.array([1.0, 1.001], np.float32), 9 << 55, b"clone", 0), rng, 0.5, record=False)
    assert clone.relaxations >= 1 or clone.repeat_fallback


def test_registry_persists_all_elements(tmp_path):
    path = tmp_path / "reg.npz"
    reg = VisualRegistry(path)
    rng = random.Random(4)
    for _ in range(30):
        draw_shape(reg, rng, "star")
    reg.save()
    loaded = VisualRegistry(path)
    assert loaded.count("shape:star") == 30
    store = loaded.kinds["shape:star"]
    assert all(store.near_hash(h) for h in store.hashes[:5])


# (1) generation: everything is drawn at runtime, with a micro layer that is always fresh
def test_shapes_cover_all_families_and_builds_are_never_identical():
    assert len(FAMILIES) >= 8
    rng = random.Random(5)
    genome = sample_genome(rng, "heart")
    assert not np.array_equal(build(genome, random.Random(1)), build(genome, random.Random(2)))
    for family in FAMILIES:
        picture = build(sample_genome(rng, family), rng)
        assert picture.shape == (128, 128, 4) and 300 < int((picture[..., 3] > 127).sum()) < 128 * 128 * 0.95


def test_generated_objects_are_different_every_time_and_well_formed():
    rng = random.Random(6)
    assert len(GENERATORS) >= 18
    for word in GENERATORS:
        a, _ = GENERATORS[word](rng)
        b, _ = GENERATORS[word](rng)
        for mesh in (a, b):
            assert np.isfinite(mesh.pos).all() and mesh.n_triangles > 50
        assert a.n_vertices != b.n_vertices or not np.allclose(a.pos, b.pos) or not np.allclose(a.colors(), b.colors())


def test_words_without_a_generator_report_it():
    assert has_generator("Apple") and not has_generator("no_such_word_xyz")
    assert draw_object(VisualRegistry(), random.Random(1), "no_such_word_xyz") is None


def test_generated_object_is_registered_and_has_a_hash():
    reg = VisualRegistry()
    drawn, mesh = draw_object(reg, random.Random(7), "pumpkin")
    assert reg.count("object:pumpkin") == 1 and drawn.dhash != 0 and mesh.n_triangles > 100
    assert abs(float(mesh.size().max()) - 1.0) < 1e-3


# (4) footage windows
def test_windows_never_overlap_and_run_out(tmp_path):
    windows = footage.FootageWindows(tmp_path / "w.json")
    starts = []
    while (start := windows.fresh_start("clip", 20.0, 5.5)) is not None:
        windows.claim("clip", start, 5.5)
        starts.append(start)
    assert starts == [0.0, 5.5, 11.0] and windows.fresh_start("clip", 20.0, 5.5) is None
    assert windows.fresh_start("other", 20.0, 5.5) == 0.0
    windows.save()
    assert footage.FootageWindows(tmp_path / "w.json").fresh_start("clip", 20.0, 5.5) is None


def test_a_clip_shorter_than_the_slot_has_no_window():
    assert footage.FootageWindows().fresh_start("c", 4.0, 5.5) is None


# (7c) the per-video report
def test_report_counts_everything():
    reg = VisualRegistry()
    report = VideoReport()
    rng = random.Random(8)
    for family in ("star", "heart", "burst"):
        report.add(draw_shape(reg, rng, family)[0])
    summary = report.summary()
    assert summary["generated"] == 3 and summary["stored_pictures"] == 0 and summary["repeat_fallbacks"] == 0
    assert set(summary) >= {"draws", "retries", "relaxations", "macro_shots", "footage_fresh", "generated_objects"}


# (7b) simulation of many videos: zero reused genomes, zero hash collisions
def test_simulation_has_no_reused_elements():
    from tools.simulate_visuals import simulate
    result = simulate(int(os.environ.get("SIM_VIDEOS", "25")), verbose=False)
    assert result["hash_collisions_within_4_bits"] == 0 and result["duplicate_hashes"] == 0
    assert result["elements"] >= 25 * 30
    assert result["repeat_fallbacks"] <= 0.02 * result["generated"]


def test_long3d_never_imports_the_shorts_engine():
    """The repositories carry no shorts_engine; a leftover import silently sent every 3D scene to the flat renderer."""
    for path in sorted((ROOT / "long3d").rglob("*.py")):
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^\s*(from|import)\s+shorts_engine", text, re.M), path


def test_letters_get_eyes_without_the_shorts_engine():
    from long3d.assembler import letter_with_eyes
    from long3d.g3d.inflate import find_font, inflate_image, letter_picture, sample_inflate
    mesh = inflate_image(letter_picture("B", find_font(ROOT), (30, 200, 60)), sample_inflate(5, eyes=False), 5, 1.0, res=100)
    assert letter_with_eyes(mesh, 5).n_vertices > mesh.n_vertices
