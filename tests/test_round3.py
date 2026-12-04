from pathlib import Path
import random

from long3d.strict import approval
from long3d.strict.look import available_fonts, project_fonts
from long3d.strict.objects import GENERATORS, draw_object
from long3d.strict.registry import ROLLING_WINDOWS, VisualRegistry
from long3d.strict.shapes import draw_shape


def test_windows_per_kind():
    assert ROLLING_WINDOWS == {"shape:": 30, "object:": 12, "letter:": 18, "stage": 45}
    reg = VisualRegistry()
    for name, expected in (("shape:star", 30), ("object:egg", 12), ("letter:A", 18), ("stage", 45)):
        assert reg.kind(name, 4).window == expected


def test_objects_older_than_the_window_may_come_back_but_newer_ones_may_not():
    reg = VisualRegistry()
    rng = random.Random(1)
    reg.begin_video()
    draw_object(reg, rng, "egg")
    for _ in range(ROLLING_WINDOWS["object:"] - 1):
        reg.begin_video()
    assert reg.count("object:egg") == 1
    reg.begin_video()
    assert reg.count("object:egg") == 0


def test_object_choice_prefers_the_typical_build():
    """Among several valid builds the one nearest the word's typical proportions wins, so apples keep looking like apples."""
    rng = random.Random(0)
    raw = [GENERATORS["apple"](rng)[1] for _ in range(60)]
    chosen = [draw_object(VisualRegistry(), random.Random(seed), "apple")[0].vector for seed in range(20)]
    centre_w, centre_h = 0.975, 0.95   # middle of the generator's width and height ranges
    spread = lambda rows: sum(abs(r[0] - centre_w) + abs(r[1] - centre_h) for r in rows) / len(rows)  # noqa: E731
    assert spread(chosen) < spread(raw) * 0.92


def test_pending_words_use_the_stored_picture_until_approved(tmp_path, monkeypatch):
    for word in ("dog", "cat", "nose", "volcano", "drum", "zipper"):
        assert word in GENERATORS and not approval.enabled(word)
        assert draw_object(VisualRegistry(), random.Random(2), word) is None
    approved = tmp_path / "approved.txt"
    approved.write_text("# approved\ndog\n", encoding="utf-8")
    monkeypatch.setattr(approval, "APPROVED_FILE", approved)
    assert approval.enabled("dog") and not approval.enabled("cat")
    assert draw_object(VisualRegistry(), random.Random(2), "dog") is not None


def test_project_fonts_are_added_to_the_list(tmp_path):
    (tmp_path / "fonts").mkdir()
    for name in ("A.ttf", "B.otf", "notes.txt"):
        (tmp_path / "fonts" / name).write_bytes(b"x")
    assert [p.name for p in project_fonts(tmp_path)] == ["A.ttf", "B.otf"]
    assert project_fonts(tmp_path / "missing") == []
    assert available_fonts(root=tmp_path)[:2] == project_fonts(tmp_path)


def test_icons_still_pass():
    reg = VisualRegistry()
    reg.begin_video()
    assert draw_shape(reg, random.Random(3), "gear")[0].repeat_fallback is False
