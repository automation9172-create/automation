from datetime import date, datetime, timezone
import json
from pathlib import Path
import random
import re

import pytest

from phonics_engine import failover
from phonics_engine.youtube_upload import PUBLISH_SLOTS, _choose_title, _metadata, _read_lines, _title_is_truthful

ROOT = Path(__file__).resolve().parents[1]
FLEET = failover.load_fleet(ROOT)
KNOWN = {"A": {"apple"}, "B": {"ball", "bee"}, "Z": {"zebra"}}
NOW = datetime(2026, 12, 5, 1, 0, tzinfo=timezone.utc)  # 06:30 India


def test_titles_file_has_the_approved_titles_and_fits_youtube():
    titles = _read_lines(ROOT / "titles.txt")
    assert len(titles) == 6 and all(len(t) <= 100 for t in titles)
    assert titles[0].startswith("ABC Song - The Alphabet") and "हिंदी वर्णमाला" in titles[1]


def test_title_is_random_never_the_previous_and_truthful():
    titles = _read_lines(ROOT / "titles.txt")
    objects = {"A": "Apple", "B": "Bee", "Z": "Zebra"}
    picked = {_choose_title(titles, objects, None, random.Random(s), KNOWN) for s in range(200)}
    assert len(picked) == 5 and not any("B for Ball" in t for t in picked)
    assert all(_choose_title(titles, objects, titles[0], random.Random(s), KNOWN) != titles[0] for s in range(100))
    assert any("B for Ball" in _choose_title(titles, {**objects, "B": "Ball"}, None, random.Random(s), KNOWN) for s in range(200))


def test_ordinary_wording_is_not_treated_as_a_claim():
    assert _title_is_truthful("Letter Sounds A to Z for Kids", {"Z": "Zebra"}, KNOWN)
    assert not _title_is_truthful("B for Ball", {"B": "Bee"}, KNOWN)


def test_description_comes_from_the_file_exactly():
    manifest = {"scenes": [{"letter": "A", "object": "Apple"}]}
    title, description, tags = _metadata(manifest, root=ROOT)
    assert description == (ROOT / "description.txt").read_text(encoding="utf-8").strip()
    assert description.startswith("Welcome to a fun and colorful") and "#AIsForApple" in description and tags


def test_six_slots_two_per_repository():
    assert len(PUBLISH_SLOTS) == 6 == len(failover.SLOT_TIMES)
    owners = [failover.owner_of(name, FLEET) for name, _ in failover.SLOT_TIMES]
    assert {r: owners.count(r) for r in FLEET} == {r: 2 for r in FLEET}
    assert all(PUBLISH_SLOTS[name] == when for name, when in failover.SLOT_TIMES)


def test_every_slot_has_exactly_one_owner_and_two_ordered_standbys():
    for name, _ in failover.SLOT_TIMES:
        ranks = sorted(failover.rank_in_slot(repo, name, FLEET) for repo in FLEET)
        assert ranks == [0, 1, 2]
        times = [failover.trigger_time(name, r) for r in range(3)]
        assert times == sorted(times)


def test_workflow_is_paused_but_the_slot_table_can_still_produce_the_schedule():
    text = (ROOT / ".github" / "workflows" / "generate-and-upload.yml").read_text(encoding="utf-8")
    assert not re.findall(r'cron: "([^"]+)"', text), "daily uploads must stay paused until the owner enables them"
    assert "\n  schedule:" not in text and "2099-01-01" in text
    assert len(failover.all_crons()) == 15 and "failover decide" in text and "generate-shorts" not in text


class FakeResponse:
    def __init__(self, status, body=""):
        self.status_code, self.text = status, body


class FakePeers:
    """Pretends to be the GitHub contents API for the peers' receipt files."""

    def __init__(self, uploaded=None, fail=False):
        self.uploaded, self.fail = uploaded or {}, fail

    def get(self, url, headers=None, timeout=None):
        if self.fail:
            import requests
            raise requests.ConnectionError("down")
        repo = "/".join(url.split("/repos/")[1].split("/")[:2])
        if repo in self.uploaded and url.endswith("youtube_upload_history.json"):
            return FakeResponse(200, json.dumps({"entries": [{"scheduled_publish_at": self.uploaded[repo]}]}))
        return FakeResponse(404)


def make_root(tmp_path, receipts=()):
    (tmp_path / "fleet.json").write_text(json.dumps({"repos": FLEET}), encoding="utf-8")
    (tmp_path / ".phonics_work").mkdir()
    (tmp_path / ".phonics_work" / "youtube_upload_history.json").write_text(json.dumps({"entries": [{"scheduled_publish_at": r} for r in receipts]}), encoding="utf-8")
    return tmp_path


def slot_publish(name, day=date(2026, 12, 5)):
    return failover.publish_time(name, day).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def test_owner_runs_on_its_own_trigger_and_others_do_not(tmp_path):
    root = make_root(tmp_path)
    cron = failover.cron_for("s1", 0)
    assert failover.decide(root, FLEET[0], cron, now=NOW).run
    assert not failover.decide(root, FLEET[1], cron, now=NOW).run
    assert not failover.decide(root, FLEET[2], cron, now=NOW).run


def test_owner_skips_when_its_own_receipt_exists(tmp_path):
    root = make_root(tmp_path, [slot_publish("s1")])
    result = failover.decide(root, FLEET[0], failover.cron_for("s1", 0), now=NOW)
    assert not result.run and "already uploaded" in result.reason


def test_standby_takes_over_only_when_the_owner_is_verified_missing(tmp_path):
    root = make_root(tmp_path)
    cron = failover.cron_for("s1", 1)
    tokens = {FLEET[0]: "t"}
    assert failover.decide(root, FLEET[1], cron, now=NOW, tokens=tokens, session=FakePeers()).run
    done = FakePeers({FLEET[0]: slot_publish("s1")})
    skipped = failover.decide(root, FLEET[1], cron, now=NOW, tokens=tokens, session=done)
    assert not skipped.run and FLEET[0] in skipped.reason


def test_standby_stands_down_when_it_cannot_verify(tmp_path):
    root = make_root(tmp_path)
    cron = failover.cron_for("s1", 1)
    for tokens, session in (({}, FakePeers()), ({FLEET[0]: "t"}, FakePeers(fail=True))):
        result = failover.decide(root, FLEET[1], cron, now=NOW, tokens=tokens, session=session)
        assert not result.run and "cannot verify" in result.reason


def test_second_standby_checks_both_earlier_repositories(tmp_path):
    root = make_root(tmp_path)
    cron = failover.cron_for("s1", 2)
    tokens = {FLEET[0]: "a", FLEET[1]: "b"}
    assert failover.decide(root, FLEET[2], cron, now=NOW, tokens=tokens, session=FakePeers()).run
    assert not failover.decide(root, FLEET[2], cron, now=NOW, tokens=tokens, session=FakePeers({FLEET[1]: slot_publish("s1")})).run
    assert not failover.decide(root, FLEET[2], cron, now=NOW, tokens={FLEET[0]: "a"}, session=FakePeers()).run


def test_unknown_repository_and_foreign_trigger_never_run(tmp_path):
    root = make_root(tmp_path)
    assert not failover.decide(root, "someone/else", failover.cron_for("s1", 0), now=NOW).run
    assert not failover.decide(root, FLEET[0], "0 0 1 1 *", now=NOW).run


def test_peer_ledgers_are_merged_without_duplicates(tmp_path):
    root = make_root(tmp_path)
    local = root / ".phonics_work" / "content_history.json"
    local.write_text(json.dumps({"version": 3, "usage_counts": {"music": {"a": 1}}, "entries": [{"signature": "x"}]}), encoding="utf-8")

    class Ledger(FakePeers):
        def get(self, url, headers=None, timeout=None):
            if "content_history.json" in url:
                return FakeResponse(200, json.dumps({"entries": [{"signature": "x"}, {"signature": "y"}], "usage_counts": {"music": {"a": 3, "b": 2}}}))
            return FakeResponse(404)

    added = failover.merge_histories(root, {FLEET[1]: "t"}, FLEET[0], session=Ledger())
    merged = json.loads(local.read_text(encoding="utf-8"))
    assert added == 1 and [e["signature"] for e in merged["entries"]] == ["x", "y"]
    assert merged["usage_counts"]["music"] == {"a": 3, "b": 2}


def test_late_trigger_still_resolves_todays_slot(tmp_path):
    root = make_root(tmp_path)
    result = failover.decide(root, FLEET[0], failover.cron_for("s4", 0), now=datetime(2026, 12, 5, 7, 30, tzinfo=timezone.utc))
    assert result.run and result.slot == "s4" and result.publish_at.startswith("2026-12-05")


def test_main_renderer_falls_back_to_flat_when_3d_is_missing(monkeypatch):
    import logging
    import sys
    from phonics_engine import main as engine_main
    monkeypatch.setitem(sys.modules, "long3d.assembler", None)
    chosen = engine_main._make_renderer(config=type("C", (), {"resolution": (1920, 1080)})(), media=None, logger=logging.getLogger("t"), root=ROOT)
    assert type(chosen).__name__ == "VideoAssembler"


def test_peer_visual_registries_and_footage_windows_are_merged(tmp_path):
    import random

    from long3d.strict.registry import VisualRegistry
    from long3d.strict.shapes import draw_shape

    root = make_root(tmp_path)
    peer_dir = tmp_path / "peer"
    peer_dir.mkdir()
    peer = VisualRegistry(peer_dir / "reg.npz")
    rng = random.Random(1)
    for _ in range(12):
        draw_shape(peer, rng, "star")
    peer.save()
    blob = (peer_dir / "reg.npz").read_bytes()

    class Visuals(FakeResponse):
        def __init__(self, status, body="", content=b""):
            super().__init__(status, body)
            self.content = content

    class Peers:
        def get(self, url, headers=None, timeout=None):
            if url.endswith("visual_registry.npz"):
                return Visuals(200, content=blob)
            if url.endswith("footage_windows.json"):
                return Visuals(200, json.dumps({"clip": [[0.0, 5.5]]}))
            return Visuals(404)

    added = failover.merge_visuals(root, {FLEET[1]: "t"}, FLEET[0], session=Peers())
    assert added == 12
    assert VisualRegistry(root / ".phonics_work" / "visual_registry.npz").count("shape:star") == 12
    assert json.loads((root / ".phonics_work" / "footage_windows.json").read_text())["clip"] == [[0.0, 5.5]]
    assert failover.merge_visuals(root, {FLEET[1]: "t"}, FLEET[0], session=Peers()) == 0   # merging twice adds nothing


def test_workflow_persists_the_registry_with_the_ledger():
    text = (ROOT / ".github" / "workflows" / "generate-and-upload.yml").read_text(encoding="utf-8")
    assert "visual_registry.npz" in text and "footage_windows.json" in text
