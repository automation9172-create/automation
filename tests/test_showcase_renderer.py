from __future__ import annotations

import logging
from pathlib import Path

from phonics_engine import main as engine_main
from phonics_engine.config import load_config
from phonics_engine.showcase_renderer import ShowcaseAssembler

ROOT = Path(__file__).resolve().parents[1]


def _renderer(tmp_path=None) -> ShowcaseAssembler:
    return ShowcaseAssembler(load_config(ROOT / "config.json"), None, logging.getLogger("t"), ROOT)


def test_showcase_is_the_default_renderer(monkeypatch):
    monkeypatch.delenv("PHONICS_RENDERER", raising=False)
    chosen = engine_main._make_renderer(load_config(ROOT / "config.json"), None, logging.getLogger("t"), ROOT)
    assert type(chosen) is ShowcaseAssembler


def test_videos_start_on_the_lesson_not_an_intro():
    assert load_config(ROOT / "config.json").intro_enabled is False


def test_letter_and_longest_word_fit_on_screen():
    renderer = _renderer()
    letter = renderer._letter("W", 0, 0, 1)
    word = renderer._word("CHRISTMAS TREE HELICOPTER", 0)
    assert letter.height <= renderer.height and letter.width <= renderer.width * 0.6
    assert word.width <= renderer.width


class _Media:
    def probe_duration(self, path):
        return 8.0


def test_clip_parts_are_fresh_first_then_reused_oldest_first(tmp_path):
    renderer = _renderer()
    renderer.media = _Media()
    renderer.windows.path = tmp_path / "windows.json"
    renderer.windows.used = {}
    clip = tmp_path / "apple_1.mp4"
    clip.write_bytes(b"x")
    assert [renderer._window(clip, 4.0) for _ in range(4)] == [0.0, 4.0, 0.0, 4.0]
