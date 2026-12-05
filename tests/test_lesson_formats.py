"""Lesson formats vary what each video teaches while the channel's A-for-Apple titles and thumbnails stay true."""
from __future__ import annotations

import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

from phonics_engine.assets import AssetScanner, normalize_asset_name
from phonics_engine.config import EngineConfig, load_config
from phonics_engine.formats import FORMATS, available_formats, required_distance
from phonics_engine.history import ContentHistory
from phonics_engine.main import _manifest
from phonics_engine.metadata import word_listing
from phonics_engine.planner import TimelinePlanner

ROOT = Path(__file__).resolve().parents[1]


class FakeMedia:
    def probe_duration(self, path: Path) -> float:
        return 1.6 if "voices" in Path(path).as_posix() else 120.0


def _planner(seed: int = 3, usage: dict | None = None):
    config = load_config(ROOT / "config.json")
    scanner = AssetScanner(ROOT, config)
    return TimelinePlanner(scanner, FakeMedia(), config, random.Random(seed), usage_counts=usage or {}), scanner.scan(), config


def test_every_format_builds_a_full_length_a_to_z_lesson_that_teaches_a_for_apple():
    planner, matches, config = _planner()
    for key in FORMATS:
        plan = planner.build(matches, key)
        assert plan.lesson_format == key
        assert plan.estimated_duration >= config.minimum_video_duration_seconds
        assert any(s.letter == "A" and s.asset.name == "apple" for s in plan.educational_scenes), key
        assert {s.letter for s in plan.educational_scenes} == set("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), key   # titles say A to Z
        letters = [s.letter for s in plan.educational_scenes]
        assert all(a != b or s1.asset != s2.asset for a, b, s1, s2 in zip(letters, letters[1:], plan.educational_scenes, plan.educational_scenes[1:]))


def test_format_shapes():
    planner, matches, _ = _planner()
    order = lambda key: "".join(dict.fromkeys(s.letter for s in planner.build(matches, key).educational_scenes))  # noqa: E731
    assert order("classic") == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert order("three_words") == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    assert order("two_words") == "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    two = planner.build(matches, "two_words").educational_scenes
    assert sum(1 for x, y in zip(two, two[1:]) if x.letter == y.letter == "B") >= 1   # two different B words in a row


def test_formats_are_balanced_by_history():
    names = {letter: [a.name for a in assets] for letter, assets in _planner()[1].items()}
    keys = [fmt.key for fmt in available_formats(names)]
    assert set(keys) == set(FORMATS)
    used = Counter({key: 5 for key in keys})
    used["two_words"] = 0
    planner, matches, _ = _planner(seed=11, usage={"formats": used})
    picks = Counter(planner.choose_format(matches).key for _ in range(300))
    assert picks.most_common(1)[0][0] == "two_words" and len(picks) == len(keys)


def test_history_keeps_formats_apart_and_scales_their_gates(tmp_path: Path):
    planner, matches, config = _planner(seed=7)
    history = ContentHistory(tmp_path)
    classic = planner.build(matches, "classic")
    history.record(classic, "c", tmp_path / "a.mp4", minimum_object_distance=12, minimum_content_distance=21)
    # the same words in Z-to-A order is a different lesson; its route never collides with the A-Z one
    other = replace(classic, lesson_format="two_words")
    assert history.route_signature(other) != history.route_signature(classic)
    assert history.originality_check(other, 12, 21)[0]
    assert history.usage_counts("formats")["classic"] == 1
    assert required_distance(12, "classic", 26) == 12
    assert required_distance(12, "two_words", 26) == round(12 * 26 / 26 * 1.0)


def test_every_format_keeps_producing_fresh_lessons(tmp_path: Path):
    for key in FORMATS:
        _fresh_lessons(tmp_path / key, key)


def _fresh_lessons(tmp_path: Path, key: str):
    planner, matches, config = _planner(seed=21)
    history = ContentHistory(tmp_path)
    recorded = 0
    for attempt in range(14):
        plan = planner.build(matches, key)
        if history.contains_route(history.route_signature(plan)):
            continue
        if history.originality_check(plan, config.minimum_object_route_distance, config.minimum_content_route_distance, config.minimum_visual_route_distance)[0]:
            history.record(plan, "c", tmp_path / f"{attempt}.mp4", minimum_object_distance=config.minimum_object_route_distance,
                           minimum_content_distance=config.minimum_content_route_distance, minimum_visual_distance=config.minimum_visual_route_distance)
            recorded += 1
    assert recorded >= 6, (key, recorded)


def test_misspelled_recordings_join_their_picture():
    assert normalize_asset_name("dainosaur1.mp3") == "dinosaur"
    assert normalize_asset_name("snial1.mp3") == "snail"
    assert normalize_asset_name("voilin2.mp3") == "violin"
    assert any(a.name == "dinosaur" for a in _planner()[1]["D"])


def test_stock_footage_is_off_by_default():
    assert not EngineConfig().pixabay_enabled and not EngineConfig().pexels_enabled
    config = load_config(ROOT / "config.json")
    assert not config.pixabay_enabled and not config.pexels_enabled


def test_description_listing_names_each_videos_words():
    planner, matches, _ = _planner()
    listing = word_listing(_manifest(planner.build(matches, "classic")))
    assert listing.startswith("A for Apple · B for ") and listing.rstrip().split(" · ")[-1].startswith("Z for ")


def test_every_lesson_starts_at_a_and_ends_on_z_in_alphabet_order():
    planner, matches, _ = _planner(seed=9)
    for key in FORMATS:
        letters = [scene.letter for scene in planner.build(matches, key).educational_scenes]
        assert letters[0] == "A" and letters[-1] == "Z", key
        rounds = "".join(dict.fromkeys(letters))
        assert rounds == "ABCDEFGHIJKLMNOPQRSTUVWXYZ", key
        assert all(a <= b or b == "A" for a, b in zip(letters, letters[1:])), key   # letters only go up, then restart at A
