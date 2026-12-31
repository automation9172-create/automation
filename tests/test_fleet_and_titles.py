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
NOW = datetime(2026, 12, 5, 1, 0, tzinfo=timezone.utc)  # 06:30 India; s1 releases 08:30 India (03:00 UTC)


def test_titles_file_has_the_approved_titles_and_fits_youtube():
    titles = _read_lines(ROOT / "titles.txt")
    assert len(titles) == 4 and all(len(t) <= 100 for t in titles)
    # no title copied from another channel and none promising songs of numbers or a Hindi alphabet the lessons lack
    assert not any("ABCs & 123s" in t or "TWO Words" in t or "ABC & 123" in t for t in titles)
    assert titles[-1].startswith("A for Apple | ABCD Alphabet for Toddlers")


def test_title_is_random_never_the_previous_and_truthful():
    titles = _read_lines(ROOT / "titles.txt") + ["B for Ball Phonics"]
    objects = {"A": "Apple", "B": "Bee", "Z": "Zebra"}
    picked = {_choose_title(titles, objects, None, random.Random(s), KNOWN) for s in range(200)}
    assert len(picked) == 4 and not any("B for Ball" in t for t in picked)
    assert all(_choose_title(titles, objects, titles[0], random.Random(s), KNOWN) != titles[0] for s in range(100))
    assert any("B for Ball" in _choose_title(titles, {**objects, "B": "Ball"}, None, random.Random(s), KNOWN) for s in range(200))


def test_ordinary_wording_is_not_treated_as_a_claim():
    assert _title_is_truthful("Letter Sounds A to Z for Kids", {"Z": "Zebra"}, KNOWN)
    assert not _title_is_truthful("B for Ball", {"B": "Bee"}, KNOWN)


def test_description_is_the_file_as_written_plus_this_videos_words():
    manifest = {"scenes": [{"letter": "A", "object": "Apple"}]}
    title, description, tags = _metadata(manifest, root=ROOT)
    assert description.startswith((ROOT / "description.txt").read_text(encoding="utf-8").strip())
    assert "In this video: A for Apple\n\nAbout this video: an original animated phonics lesson" in description
    assert description.startswith("Welcome to a fun and colorful") and "#AIsForApple" in description and tags


def test_five_slots_india_and_us_shared_by_three_repositories():
    assert len(PUBLISH_SLOTS) == 5 == len(failover.SLOT_TIMES)
    owners = [failover.owner_of(name, FLEET) for name, _ in failover.SLOT_TIMES]
    assert sorted(owners.count(r) for r in FLEET) == [1, 2, 2]
    zones = [str(failover.SLOT_ZONES[name]) for name, _ in failover.SLOT_TIMES]
    assert zones.count("Asia/Kolkata") == 3 and zones.count("America/New_York") == 2


def test_us_slots_follow_us_daylight_saving():
    winter = failover.publish_time("s5", date(2026, 12, 5)).astimezone(timezone.utc)
    summer = failover.publish_time("s5", date(2026, 7, 5)).astimezone(timezone.utc)
    assert (winter.hour, summer.hour) == (23, 22)   # 18:30 in New York both times
    assert all(PUBLISH_SLOTS[name] == when for name, when in failover.SLOT_TIMES)


def test_every_slot_has_exactly_one_owner_and_two_ordered_standbys():
    for name, _ in failover.SLOT_TIMES:
        ranks = sorted(failover.rank_in_slot(repo, name, FLEET) for repo in FLEET)
        assert ranks == [0, 1, 2]
        times = [failover.trigger_time(name, r) for r in range(3)]
        assert times == sorted(times)


def test_workflow_schedule_is_one_steady_trigger():
    text = (ROOT / ".github" / "workflows" / "generate-and-upload.yml").read_text(encoding="utf-8")
    assert re.findall(r'cron: "([^"]+)"', text) == failover.all_crons() == [failover.WORKFLOW_CRON]
    assert "generate-shorts" not in text and "failover decide" in text and "failover claim" in text


class FakeResponse:
    def __init__(self, status, body=""):
        self.status_code, self.text = status, body


class FakePeers:
    """Pretends to be the GitHub contents API for the peers' receipt, claim and fleet files."""

    def __init__(self, uploaded=None, fail=False, claims=None, private=(), busy=None):
        self.uploaded, self.fail, self.claims, self.private = uploaded or {}, fail, claims or {}, set(private)
        # every other slot around the test day is already done somewhere in the fleet, so only the slot under test is open
        self.busy = busy_elsewhere() if busy is None else busy
        self.headers = []

    def get(self, url, headers=None, timeout=None):
        self.headers.append(headers or {})
        if self.fail:
            import requests
            raise requests.ConnectionError("down")
        repo = "/".join(url.split("/repos/")[1].split("/")[:2])
        if repo in self.private:
            return FakeResponse(404)
        if url.endswith("youtube_upload_history.json"):
            done = self.busy + ([self.uploaded[repo]] if repo in self.uploaded else [])
            return FakeResponse(200, json.dumps({"entries": [{"scheduled_publish_at": p} for p in done]}))
        if repo in self.claims and url.endswith("slot_claims.json"):
            return FakeResponse(200, json.dumps(self.claims[repo]))
        if url.endswith("fleet.json"):
            return FakeResponse(200, json.dumps({"repos": FLEET}))
        return FakeResponse(404)


def busy_elsewhere(keep="s1", keep_day=date(2026, 12, 5)):
    """Receipts for every slot around the test day except the one under test, so overlapping windows do not interfere."""
    days = [date(2026, 12, d) for d in range(3, 8)]
    return [slot_publish(n, d) for d in days for n, _ in failover.SLOT_TIMES if not (n == keep and d == keep_day)]


def make_root(tmp_path, receipts=()):
    (tmp_path / "fleet.json").write_text(json.dumps({"repos": FLEET}), encoding="utf-8")
    (tmp_path / ".phonics_work").mkdir()
    (tmp_path / ".phonics_work" / "youtube_upload_history.json").write_text(json.dumps({"entries": [{"scheduled_publish_at": r} for r in receipts]}), encoding="utf-8")
    return tmp_path


def slot_publish(name, day=date(2026, 12, 5)):
    return failover.publish_time(name, day).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def at(hour, minute=0, day=5):
    return datetime(2026, 12, day, hour, minute, tzinfo=timezone.utc)


def test_owner_runs_whatever_cron_line_fired(tmp_path):
    root = make_root(tmp_path)
    # 06:30 India: the owner (rank 0) of s1 runs whichever cron line fired
    for cron in ("7,37 * * * *", "17 3 * * *", "0 0 1 1 *", None):
        result = failover.decide(root, FLEET[0], cron, now=NOW, session=FakePeers())
        assert result.run and result.slot == "s1" and result.publish_at == slot_publish("s1")


def test_standby_waits_for_its_window(tmp_path):
    root = make_root(tmp_path)
    early = at(23, 30, day=4)  # 05:00 India: s1 owner window open (from 04:30), standby windows not yet (06:30 / 07:30)
    assert failover.decide(root, FLEET[0], now=early, session=FakePeers()).run
    assert not failover.decide(root, FLEET[1], now=early, session=FakePeers()).run
    assert not failover.decide(root, FLEET[2], now=early, session=FakePeers()).run


def test_owner_skips_when_its_own_receipt_exists(tmp_path):
    root = make_root(tmp_path, [slot_publish("s1")])
    result = failover.decide(root, FLEET[0], now=NOW, session=FakePeers())
    assert not result.run and "already uploaded" in result.reason


def test_standby_takes_over_only_when_the_owner_is_verified_missing(tmp_path):
    root = make_root(tmp_path)
    result = failover.decide(root, FLEET[1], now=NOW, session=FakePeers())
    assert result.run and result.slot == "s1" and result.rank == 1
    skipped = failover.decide(root, FLEET[1], now=NOW, session=FakePeers({FLEET[0]: slot_publish("s1")}))
    assert not skipped.run and FLEET[0] in skipped.reason


def test_peers_are_read_without_tokens_and_with_them_when_given(tmp_path):
    root = make_root(tmp_path)
    anonymous = FakePeers()
    failover.decide(root, FLEET[1], now=NOW, session=anonymous)
    assert anonymous.headers and all("Authorization" not in h for h in anonymous.headers)
    authed = FakePeers()
    failover.decide(root, FLEET[1], now=NOW, tokens={FLEET[0]: "t"}, session=authed)
    assert any(h.get("Authorization") == "Bearer t" for h in authed.headers)


def test_a_fresh_claim_blocks_takeover_and_a_stale_one_does_not(tmp_path):
    root = make_root(tmp_path)
    fresh = {slot_publish("s1"): {"repository": FLEET[0], "claimed_at": "2026-12-05T00:30:00Z"}}
    stale = {slot_publish("s1"): {"repository": FLEET[0], "claimed_at": "2026-12-04T21:00:00Z"}}
    assert not failover.decide(root, FLEET[1], now=NOW, session=FakePeers(claims={FLEET[0]: fresh})).run
    assert failover.decide(root, FLEET[1], now=NOW, session=FakePeers(claims={FLEET[0]: stale})).run


def test_late_owner_stands_down_when_a_standby_already_claimed(tmp_path):
    root = make_root(tmp_path)
    claim = {slot_publish("s1"): {"repository": FLEET[1], "claimed_at": "2026-12-05T00:50:00Z"}}
    assert not failover.decide(root, FLEET[0], now=NOW, session=FakePeers(claims={FLEET[1]: claim})).run


def test_standby_stands_down_when_it_cannot_verify(tmp_path):
    root = make_root(tmp_path, [slot_publish("s5", date(2026, 12, 4))])   # its own open slot is already done
    for session in (FakePeers(fail=True), FakePeers(private={FLEET[0]})):
        result = failover.decide(root, FLEET[1], now=NOW, session=session)
        assert not result.run and "cannot verify" in result.reason
    # the owner never waits for peers it cannot read
    assert failover.decide(root, FLEET[0], now=NOW, session=FakePeers(fail=True)).run


def test_second_standby_checks_both_earlier_repositories(tmp_path):
    root = make_root(tmp_path)
    late = at(2, 10)  # 07:40 India: second standby window for s1 is open (from 07:30)
    assert failover.decide(root, FLEET[2], now=late, session=FakePeers()).slot == "s1"
    blocked = failover.decide(root, FLEET[2], now=late, session=FakePeers({FLEET[1]: slot_publish("s1")}))
    assert blocked.slot != "s1"


def test_missed_slot_is_recovered_late_then_given_up(tmp_path):
    root = make_root(tmp_path)
    recovered = failover.decide(root, FLEET[0], now=at(4, 0), session=FakePeers())  # 09:30 India, s1 released 08:30
    assert recovered.run and recovered.slot == "s1"
    gone = failover.decide(root, FLEET[0], now=at(6, 10), session=FakePeers())  # 11:40 India, past the 3 h grace
    assert not (gone.run and gone.slot == "s1")


def test_us_evening_slot_is_recovered_on_the_next_utc_day(tmp_path):
    root = make_root(tmp_path)
    owner = failover.owner_of("s5", FLEET)
    result = failover.decide(root, owner, now=at(1, 10), session=FakePeers(busy=busy_elsewhere("s5", date(2026, 12, 4))))  # 20:10 New York on the 4th (already the 5th in UTC and India), 1 h 40 past release
    assert result.run and result.slot == "s5" and result.publish_at == slot_publish("s5", date(2026, 12, 4))


def simulate_day(dead, days=1, seed=7):
    """Triggers every 30 minutes with random lateness and 20 % dropped; ``dead`` repositories never run.
    Returns {repository: [publish_at, ...]} of the uploads."""
    rng = random.Random(seed)
    receipts = {repo: [] for repo in FLEET}
    claims = {repo: {} for repo in FLEET}

    class Live(FakePeers):
        def get(self, url, headers=None, timeout=None):
            repo = "/".join(url.split("/repos/")[1].split("/")[:2])
            if url.endswith("youtube_upload_history.json"):
                return FakeResponse(200, json.dumps({"entries": [{"scheduled_publish_at": p} for p in receipts[repo]]}))
            if url.endswith("slot_claims.json"):
                return FakeResponse(200, json.dumps(claims[repo]))
            if url.endswith("fleet.json"):
                return FakeResponse(200, "{}")
            return FakeResponse(404)

    import tempfile
    roots = {}
    for repo in FLEET:
        roots[repo] = Path(tempfile.mkdtemp())
        (roots[repo] / "fleet.json").write_text(json.dumps({"repos": FLEET}), encoding="utf-8")
    start = datetime(2026, 12, 4, 18, 30, tzinfo=timezone.utc)  # 00:00 India on the 5th; covers the 5th's US slots too
    from datetime import timedelta
    for step in range(48 * days + 24):
        for repo in FLEET:
            if repo in dead or rng.random() < 0.2:  # 20 % of events dropped
                continue
            now = start + timedelta(minutes=30 * step + rng.randint(0, 50))
            (roots[repo] / ".phonics_work").mkdir(exist_ok=True)
            (roots[repo] / ".phonics_work" / "youtube_upload_history.json").write_text(
                json.dumps({"entries": [{"scheduled_publish_at": p} for p in receipts[repo]]}), encoding="utf-8")
            decision = failover.decide(roots[repo], repo, now=now, session=Live())
            if decision.run:
                claims[repo][decision.publish_at] = {"repository": repo, "claimed_at": now.isoformat()}
                receipts[repo].append(decision.publish_at)
    return receipts


DAY = {slot_publish(name) for name, _ in failover.SLOT_TIMES}


def most_in_any_24_hours(stamps):
    times = sorted(datetime.fromisoformat(p.replace("Z", "+00:00")) for p in stamps)
    return max((sum(1 for u in times if 0 <= (u - t).total_seconds() < 86400) for t in times), default=0)


def test_healthy_fleet_divides_the_five_videos_two_two_one():
    receipts = simulate_day(dead=())
    done = {repo: [p for p in receipts[repo] if p in DAY] for repo in FLEET}
    assert sorted(p for ps in done.values() for p in ps) == sorted(DAY)   # every slot exactly once
    assert {repo: len(ps) for repo, ps in done.items()} == {repo: [failover.owner_of(n, FLEET) for n, _ in failover.SLOT_TIMES].count(repo) for repo in FLEET}


def test_a_dead_repository_is_covered_without_one_repository_doing_everything():
    receipts = simulate_day(dead=(FLEET[1],))
    uploaded = [p for repo in FLEET for p in receipts[repo] if p in DAY]
    assert len(uploaded) == len(set(uploaded)) == 4        # the one-slot repository rescues one; nobody exceeds the limit
    assert all(most_in_any_24_hours(receipts[repo]) <= failover.MAX_PER_REPO_PER_DAY for repo in FLEET)


def test_two_dead_repositories_leave_the_survivor_at_its_limit():
    receipts = simulate_day(dead=(FLEET[0], FLEET[1]), days=2)
    survivor = receipts[FLEET[2]]
    assert survivor and most_in_any_24_hours(survivor) <= failover.MAX_PER_REPO_PER_DAY


def test_standby_does_not_rescue_when_it_already_has_two_videos_today(tmp_path):
    root = make_root(tmp_path)
    mine = [slot_publish("s2", date(2026, 12, 4)), slot_publish("s5", date(2026, 12, 4))]
    (root / ".phonics_work" / "youtube_upload_history.json").write_text(json.dumps({"entries": [{"scheduled_publish_at": p} for p in mine]}), encoding="utf-8")
    result = failover.decide(root, FLEET[1], now=NOW, session=FakePeers())
    assert not result.run and "limit" in result.reason


def test_peer_ledgers_are_merged_without_duplicates(tmp_path):
    root = make_root(tmp_path)
    local = root / ".phonics_work" / "content_history.json"
    local.write_text(json.dumps({"version": 3, "usage_counts": {"music": {"a": 1}}, "entries": [{"signature": "x"}]}), encoding="utf-8")

    class Ledger(FakePeers):
        def get(self, url, headers=None, timeout=None):
            if "content_history.json" in url:
                return FakeResponse(200, json.dumps({"entries": [{"signature": "x"}, {"signature": "y"}], "usage_counts": {"music": {"a": 3, "b": 2}}}))
            return FakeResponse(404)

    added = failover.merge_histories(root, {}, FLEET[0], session=Ledger())  # public peers need no token
    merged = json.loads(local.read_text(encoding="utf-8"))
    assert added == 1 and [e["signature"] for e in merged["entries"]] == ["x", "y"]
    assert merged["usage_counts"]["music"] == {"a": 3, "b": 2}


def test_main_renderer_falls_back_to_showcase_when_3d_is_missing(monkeypatch):
    monkeypatch.setenv("PHONICS_RENDERER", "3d")
    import logging
    import sys
    from phonics_engine import main as engine_main
    monkeypatch.setitem(sys.modules, "long3d.assembler", None)
    chosen = engine_main._make_renderer(config=type("C", (), {"resolution": (1920, 1080)})(), media=None, logger=logging.getLogger("t"), root=ROOT)
    assert type(chosen).__name__ == "ShowcaseAssembler"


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


def test_peers_are_read_with_the_runs_own_token_when_no_peer_token_is_set(tmp_path):
    tokens = failover.parse_tokens(None, "run-token")
    assert tokens.get(FLEET[0]) == "run-token"
    assert failover.parse_tokens('{"%s": "own"}' % FLEET[0], "run-token").get(FLEET[0]) == "own"
    assert failover.parse_tokens(None, None) == {}
    session = FakePeers()
    failover.decide(make_root(tmp_path), FLEET[1], now=NOW, tokens=tokens, session=session)
    assert session.headers and all(h.get("Authorization") == "Bearer run-token" for h in session.headers)


def test_slot_decision_needs_no_installed_packages(tmp_path):
    """The workflow decides before pip install: a due slot must be decided with the standard library only."""
    import shutil
    import subprocess
    import sys

    shutil.copy(ROOT / "fleet.json", tmp_path / "fleet.json")   # a clean root: the repository's real uploads must not matter
    code = (
        "import sys; sys.modules['requests'] = None\n"
        "import phonics_engine.failover as f\n"
        "f._http_get = lambda url, headers: (404, '') if 'fleet.json' not in url else (200, '{}')\n"
        "from datetime import datetime, timezone\n"
        f"d = f.decide(f.Path({str(tmp_path)!r}), 'dubbingfreefire1-web/abcd-videos', now=datetime(2026, 12, 5, 6, 0, tzinfo=timezone.utc))\n"
        "print(d.run, d.slot)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert out.stdout.split()[1] == "s2"


def test_heartbeat_starts_clock_checks_that_the_workflow_treats_like_schedules():
    heartbeat = (ROOT / ".github" / "workflows" / "heartbeat.yml").read_text(encoding="utf-8")
    workflow = (ROOT / ".github" / "workflows" / "generate-and-upload.yml").read_text(encoding="utf-8")
    assert "gh workflow run generate-and-upload.yml" in heartbeat and "-f mode=auto" in heartbeat
    assert "gh workflow run heartbeat.yml" in heartbeat and "actions: write" in heartbeat and "sleep 1200" in heartbeat
    assert '"${{ inputs.mode }}" == "auto"' in workflow
