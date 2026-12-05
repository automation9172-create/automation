"""Six long videos a day from three identical repositories, with failover.

Every repository carries this same code and the same ``fleet.json``. There are six daily publishing slots. Slot ``i``
belongs to repository ``i % 3``. If its owner has not uploaded that slot, the next repository in the ring takes over two
hours after the owner's start, and the third one three hours after.

The decision is driven by the clock, not by which cron line fired: GitHub delivers scheduled events late (often 30-120
minutes) and sometimes drops them, so every trigger simply asks "which slot is due for me right now and still empty?".
A takeover happens only when the earlier repositories' receipts are positively confirmed missing and none of them holds
a fresh claim (a run in progress). Peers are read through the GitHub contents API: with a token from ``PEER_TOKENS`` when
one is configured, otherwise anonymously (all three repositories are public).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from datetime import date, datetime, time as datetime_time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

INDIA = ZoneInfo("Asia/Kolkata")
US_EAST = ZoneInfo("America/New_York")
# Five public release times a day, each in its own audience's clock, so the US slots follow US daylight saving by themselves.
# India first (the channel's main audience), then the US. Slot i belongs to repository i % 3.
#   s1 08:30 India  - before school / breakfast viewing
#   s2 13:00 India  - after school for small children
#   s3 18:00 India  - India's evening peak; also 07:30-08:30 in the US morning
#   s4 15:30 US-ET  - US after-school
#   s5 18:30 US-ET  - US evening, before bedtime
SLOTS: tuple[tuple[str, datetime_time, ZoneInfo], ...] = (
    ("s1", datetime_time(8, 30), INDIA),
    ("s2", datetime_time(13, 0), INDIA),
    ("s3", datetime_time(18, 0), INDIA),
    ("s4", datetime_time(15, 30), US_EAST),
    ("s5", datetime_time(18, 30), US_EAST),
)
SLOT_TIMES: tuple[tuple[str, datetime_time], ...] = tuple((name, when) for name, when, _zone in SLOTS)
SLOT_ZONES: dict[str, ZoneInfo] = {name: zone for name, _when, zone in SLOTS}
LEAD_HOURS = 4
STANDBY_DELAY_HOURS = (0, 2, 3)  # rank 0 = owner, 1 = first standby, 2 = second standby
LATE_GRACE_HOURS = 3  # a slot can still be recovered (published at once) up to this long after its release time
CLAIM_TTL = timedelta(hours=2)  # longer than the job timeout (115 min): an older claim belongs to a dead run
CLAIMS_FILE = ".phonics_work/slot_claims.json"
# The work is divided: no repository publishes more than this many videos in any 24 hours, its own slots and rescues
# together. Five slots over three repositories means 2 + 2 + 1, so a healthy repository can never end up rendering and
# uploading everything on its own.
MAX_PER_REPO_PER_DAY = 2
LOAD_WINDOW = timedelta(hours=24)
# One steady trigger for every repository. Slot choice no longer depends on the cron line, so a late or dropped event
# only delays work by one interval instead of losing a video.
WORKFLOW_CRON = "7,37 * * * *"
RECEIPT_FILES = (".phonics_work/youtube_upload_history.json", ".phonics_work/youtube_upload_history.backup.json")
CONTENT_FILES = (".phonics_work/content_history.json", ".phonics_work/content_history.backup.json")
REGISTRY_FILE = ".phonics_work/visual_registry.npz"
WINDOWS_FILE = ".phonics_work/footage_windows.json"


@dataclass(frozen=True)
class Decision:
    run: bool
    slot: str
    rank: int
    publish_at: str
    reason: str


def load_fleet(root: Path) -> list[str]:
    data = json.loads((Path(root) / "fleet.json").read_text(encoding="utf-8"))
    repos = [str(item) for item in data["repos"]]
    if len(repos) != 3 or len(set(repos)) != 3:
        raise ValueError("fleet.json must list exactly three different repositories")
    return repos


def slot_index(name: str) -> int:
    return [slot for slot, _ in SLOT_TIMES].index(name)


def owner_of(name: str, fleet: list[str]) -> str:
    return fleet[slot_index(name) % len(fleet)]


def rank_in_slot(repository: str, name: str, fleet: list[str]) -> int:
    return (fleet.index(repository) - slot_index(name) % len(fleet)) % len(fleet)


def publish_time(name: str, day: date) -> datetime:
    """Release moment of a slot on ``day``, a date in the slot's own time zone."""
    return datetime.combine(day, dict(SLOT_TIMES)[name], tzinfo=SLOT_ZONES[name])


def trigger_time(name: str, rank: int) -> datetime_time:
    """Wall-clock time (in the slot's own zone) at which a repository of this rank starts working on the slot."""
    start = datetime.combine(date(2000, 1, 1), dict(SLOT_TIMES)[name]) - timedelta(hours=LEAD_HOURS)
    return (start + timedelta(hours=STANDBY_DELAY_HOURS[rank])).time()


def all_crons() -> list[str]:
    """The schedule the workflow needs (identical in all three repositories)."""
    return [WORKFLOW_CRON]


def window(name: str, day: date, rank: int) -> tuple[datetime, datetime]:
    """(start, deadline) in UTC during which a repository of this rank may work on the slot of this India day."""
    release = publish_time(name, day)
    start = release - timedelta(hours=LEAD_HOURS) + timedelta(hours=STANDBY_DELAY_HOURS[rank])
    return start.astimezone(timezone.utc), (release + timedelta(hours=LATE_GRACE_HOURS)).astimezone(timezone.utc)


def _iso(moment: datetime) -> str:
    return moment.astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _slot_filled(entries: list[dict], publish_at: str) -> bool:
    return any(entry.get("scheduled_publish_at") == publish_at for entry in entries if isinstance(entry, dict))


def own_entries(root: Path) -> list[dict]:
    found: list[dict] = []
    for relative in RECEIPT_FILES:
        path = Path(root) / relative
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(payload, dict) and isinstance(payload.get("entries"), list):
                found.extend(e for e in payload["entries"] if isinstance(e, dict))
    return found


def _headers(token: str | None) -> dict[str, str]:
    headers = {"Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_peer_bytes(repository: str, relative: str, token: str | None, *, session=None) -> tuple[str, bytes | None]:
    """('ok', bytes) | ('missing', None) | ('unknown', None): like fetch_peer_file for binary files."""
    import requests

    client = session or requests
    try:
        response = client.get(
            f"https://api.github.com/repos/{repository}/contents/{relative}",
            headers=_headers(token),
            timeout=(8, 60),
        )
    except requests.RequestException:
        return "unknown", None
    if response.status_code == 404:
        return "missing", None
    return ("ok", response.content) if response.status_code == 200 else ("unknown", None)


def merge_visuals(root: Path, tokens: dict[str, str], repository: str, *, session=None) -> int:
    """Union the peers' visual registries (every generated element ever used) and footage windows into this repository's copy,
    so three repositories never repeat each other's visuals. Returns the number of registry elements added."""
    import io

    import numpy as np

    from long3d.strict.registry import VisualRegistry

    root = Path(root)
    fleet = load_fleet(root)
    local_path = root / REGISTRY_FILE
    registry = VisualRegistry(local_path)
    added = 0
    windows_path = root / WINDOWS_FILE
    windows = json.loads(windows_path.read_text(encoding="utf-8")) if windows_path.is_file() else {}
    for peer in fleet:
        if peer == repository:
            continue
        status, blob = fetch_peer_bytes(peer, REGISTRY_FILE, tokens.get(peer), session=session)
        if status == "ok" and blob:
            with np.load(io.BytesIO(blob)) as data:
                for name in {key.split("|")[0] for key in data.files if "|" in key}:
                    vectors, hashes = data[f"{name}|v"].astype(np.float32), data[f"{name}|h"]
                    store = registry.kind(name, vectors.shape[1])
                    have = set(store.hashes)
                    for vec, value in zip(vectors, hashes):
                        if int(value) not in have:
                            registry._add(store, vec, int(value), np.round(vec, 3).tobytes())
                            have.add(int(value))
                            added += 1
        status, payload = fetch_peer_file(peer, WINDOWS_FILE, tokens.get(peer), session=session)
        if status == "ok" and isinstance(payload, dict):
            for key, spans in payload.items():
                mine = windows.setdefault(key, [])
                mine.extend(span for span in spans if span not in mine)
    if added:
        registry.save()
    if windows:
        windows_path.parent.mkdir(parents=True, exist_ok=True)
        windows_path.write_text(json.dumps(windows, separators=(",", ":")), encoding="utf-8")
    return added


def fetch_peer_file(repository: str, relative: str, token: str | None, *, session=None) -> tuple[str, dict | None]:
    """('ok', payload) | ('missing', None) when the repository has no such file | ('unknown', None) on any failure.

    Standard library only: the workflow's slot decision runs before the Python packages are installed."""
    url = f"https://api.github.com/repos/{repository}/contents/{relative}"
    if session is not None:
        try:
            response = session.get(url, headers=_headers(token), timeout=(8, 30))
        except Exception:  # noqa: BLE001 - any transport failure means "cannot verify"
            return "unknown", None
        code, text = response.status_code, response.text
    else:
        code, text = _http_get(url, _headers(token))
    if code == 404:
        return "missing", None
    if code != 200:
        return "unknown", None
    try:
        return "ok", json.loads(text)
    except json.JSONDecodeError:
        return "unknown", None


def _http_get(url: str, headers: dict[str, str]) -> tuple[int, str]:
    """(status, body) of a GET; status 0 when the request could not be made."""
    import urllib.error
    import urllib.request

    request = urllib.request.Request(url, headers={**headers, "User-Agent": "phonics-fleet"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except (urllib.error.URLError, OSError, ValueError):
        return 0, ""


def peer_has_slot(repository: str, publish_at: str, token: str | None, *, session=None, now: datetime | None = None) -> str:
    """'yes' (receipt found or a run in progress), 'no' (verified nothing) or 'unknown'."""
    verdicts = []
    for relative in RECEIPT_FILES:
        status, payload = fetch_peer_file(repository, relative, token, session=session)
        verdicts.append(status)
        if status == "ok" and isinstance(payload, dict) and _slot_filled(payload.get("entries", []), publish_at):
            return "yes"
    status, claims = fetch_peer_file(repository, CLAIMS_FILE, token, session=session)
    verdicts.append(status)
    if status == "ok" and isinstance(claims, dict) and _claim_is_fresh(claims.get(publish_at), now):
        return "yes"
    if any(v == "unknown" for v in verdicts):
        return "unknown"
    if all(v == "missing" for v in verdicts):
        # A private repository read without a token also answers 404. Only trust "missing" when the repository itself is
        # readable, proven by its fleet.json.
        probe, _ = fetch_peer_file(repository, "fleet.json", token, session=session)
        if probe != "ok":
            return "unknown"
    return "no"


def _claim_is_fresh(claim, now: datetime | None) -> bool:
    if not isinstance(claim, dict) or not claim.get("claimed_at"):
        return False
    try:
        when = datetime.fromisoformat(str(claim["claimed_at"]).replace("Z", "+00:00"))
    except ValueError:
        return False
    return (now or datetime.now(timezone.utc)) - when < CLAIM_TTL


def parse_tokens(raw: str | None, default: str | None = None) -> dict[str, str]:
    """Per-peer tokens from PEER_TOKENS. Peers without one get ``default`` (the run's own GITHUB_TOKEN): it can read public
    repositories at the authenticated rate limit, where anonymous reads from shared runner IPs are often throttled."""
    tokens: dict[str, str] = {}
    if raw:
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            value = None
        if isinstance(value, dict):
            tokens = {str(k): str(v) for k, v in value.items() if v}
    if default:
        return _DefaultDict(default, tokens)
    return tokens


class _DefaultDict(dict):
    def __init__(self, default: str, values: dict[str, str]) -> None:
        super().__init__(values)
        self.default = default

    def get(self, key, fallback=None):  # noqa: D401 - dict.get with a fleet-wide default token
        return super().get(key) or self.default


def due_slots(repository: str, fleet: list[str], now: datetime) -> list[tuple[str, int, str]]:
    """(slot, rank, publish_at) whose window for this repository is open now, earliest release first."""
    found = []
    for name, _ in SLOT_TIMES:
        today = now.astimezone(SLOT_ZONES[name]).date()
        for day in (today - timedelta(days=1), today, today + timedelta(days=1)):
            rank = rank_in_slot(repository, name, fleet)
            start, deadline = window(name, day, rank)
            if start <= now < deadline:
                found.append((publish_time(name, day), name, rank))
    return [(name, rank, _iso(release)) for release, name, rank in sorted(found)]


def decide(root: Path, repository: str, cron: str | None = None, *, now: datetime | None = None, tokens: dict[str, str] | None = None, session=None) -> Decision:
    """Pick the earliest due, still empty slot for this repository. ``cron`` is accepted for logging only."""
    fleet = load_fleet(root)
    if repository not in fleet:
        return Decision(False, "", -1, "", f"{repository} is not listed in fleet.json")
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    tokens = {} if tokens is None else tokens
    own = own_entries(root)
    reasons = []
    for name, rank, publish_at in due_slots(repository, fleet, now):
        if _slot_filled(own, publish_at):
            reasons.append(f"{name}: already uploaded here")
            continue
        load = recent_load(root, repository, publish_at)
        if load >= MAX_PER_REPO_PER_DAY:
            reasons.append(f"{name}: this repository already has {load} videos within 24 h (limit {MAX_PER_REPO_PER_DAY}); work stays divided")
            continue
        others = [repo for repo in fleet if repo != repository]
        earlier = [fleet[(slot_index(name) % len(fleet) + k) % len(fleet)] for k in range(rank)]
        blocked = None
        for peer in others:
            verdict = peer_has_slot(peer, publish_at, tokens.get(peer), session=session, now=now)
            if verdict == "yes":
                blocked = f"{peer} already uploaded or is uploading the slot"
                break
            if verdict == "unknown" and peer in earlier:
                blocked = f"cannot verify {peer}; standing down so the slot is not filled twice"
                break
        if blocked:
            reasons.append(f"{name}: {blocked}")
            continue
        why = "owner of the slot" if rank == 0 else "owner(s) verified missing; taking over the slot"
        return Decision(True, name, rank, publish_at, why)
    return Decision(False, "", -1, "", "; ".join(reasons) or "no slot of this repository is due now")


def _own_claims(root: Path) -> dict:
    path = Path(root) / CLAIMS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _parse(stamp: str) -> datetime | None:
    try:
        return datetime.fromisoformat(str(stamp).replace("Z", "+00:00"))
    except ValueError:
        return None


def recent_load(root: Path, repository: str, publish_at: str) -> int:
    """How many other slots this repository has published (or claimed) within 24 hours of ``publish_at``."""
    target = _parse(publish_at)
    if target is None:
        return 0
    slots = {e.get("scheduled_publish_at") for e in own_entries(root)}
    slots |= {k for k, v in _own_claims(root).items() if isinstance(v, dict) and v.get("repository", repository) == repository}
    count = 0
    for stamp in slots:
        when = _parse(stamp) if stamp else None
        if when is not None and stamp != publish_at and abs(when - target) < LOAD_WINDOW:
            count += 1
    return count


def write_claim(root: Path, repository: str, publish_at: str, *, now: datetime | None = None) -> None:
    """Record that this repository started work on a slot, so peers do not take it over while the render runs."""
    path = Path(root) / CLAIMS_FILE
    claims = {}
    if path.is_file():
        try:
            claims = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            claims = {}
    moment = now or datetime.now(timezone.utc)
    # keep the file small: drop claims older than two days
    cutoff = moment - timedelta(days=2)
    claims = {k: v for k, v in claims.items() if isinstance(v, dict) and str(v.get("claimed_at", "")) >= _iso(cutoff)}
    claims[publish_at] = {"repository": repository, "claimed_at": _iso(moment)}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(claims, indent=1, sort_keys=True), encoding="utf-8")


def merge_histories(root: Path, tokens: dict[str, str], repository: str, *, session=None) -> int:
    """Union the originality ledgers of the peers into the local copy so three repositories never repeat each other."""
    root = Path(root)
    fleet = load_fleet(root)
    local = root / CONTENT_FILES[0]
    payload = {"version": 3, "usage_counts": {}, "entries": []}
    if local.is_file():
        payload = json.loads(local.read_text(encoding="utf-8"))
    seen = {e.get("signature") for e in payload["entries"]}
    added = 0
    for peer in fleet:
        if peer == repository:
            continue
        status, remote = fetch_peer_file(peer, CONTENT_FILES[0], tokens.get(peer), session=session)
        if status != "ok" or not isinstance(remote, dict):
            continue
        for entry in remote.get("entries", []):
            if entry.get("signature") not in seen:
                payload["entries"].append(entry)
                seen.add(entry.get("signature"))
                added += 1
        for category, counts in (remote.get("usage_counts") or {}).items():
            mine = payload["usage_counts"].setdefault(category, {})
            for key, count in counts.items():
                mine[key] = max(int(mine.get(key, 0)), int(count))
    if added:
        text = json.dumps(payload, separators=(",", ":"))
        for relative in CONTENT_FILES:
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")
    return added


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Slot ownership and failover for the three-repository fleet.")
    sub = parser.add_subparsers(dest="command", required=True)
    decide_cmd = sub.add_parser("decide", help="Print run/slot/publish_at outputs for a scheduled trigger.")
    decide_cmd.add_argument("--project-root", default=".")
    decide_cmd.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    decide_cmd.add_argument("--schedule", default="")
    claim = sub.add_parser("claim", help="Record that this repository is working on a slot.")
    claim.add_argument("--project-root", default=".")
    claim.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    claim.add_argument("--publish-at", required=True)
    sync = sub.add_parser("sync-history", help="Merge peer originality ledgers into this repository's copy.")
    sync.add_argument("--project-root", default=".")
    sync.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    sub.add_parser("crons", help="Print the schedule lines the workflow needs.")
    args = parser.parse_args(argv)
    if args.command == "crons":
        print("\n".join(all_crons()))
        return 0
    if args.command == "claim":
        write_claim(Path(args.project_root), args.repository, args.publish_at)
        return 0
    tokens = parse_tokens(os.environ.get("PEER_TOKENS"), os.environ.get("GITHUB_TOKEN"))
    if args.command == "sync-history":
        print(f"added={merge_histories(Path(args.project_root), tokens, args.repository)}")
        print(f"visuals_added={merge_visuals(Path(args.project_root), tokens, args.repository)}")
        return 0
    decision = decide(Path(args.project_root), args.repository, args.schedule, tokens=tokens)
    print(f"needed={'true' if decision.run else 'false'}")
    print(f"slot_name={decision.slot or 'none'}")
    print(f"publish_at={decision.publish_at}")
    print(f"rank={decision.rank}")
    print(f"reason={decision.reason}")
    print(f"decision: {decision.reason}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
