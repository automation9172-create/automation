"""Six long videos a day from three identical repositories, with failover.

Every repository carries this same code and the same ``fleet.json``. There are six daily publishing slots. Slot ``i``
belongs to repository ``i % 3``. If its owner has not uploaded that slot, the next repository in the ring takes over two
hours after the owner's start, and the third one three hours after. A takeover happens only when the owner's upload
receipt is positively confirmed missing; if a peer cannot be checked the run stands down, so a slot is never filled
twice. Peers are read through the GitHub contents API, which needs a read-only token per peer (``PEER_TOKENS``).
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
# Public release times (India). Each repository starts rendering LEAD_HOURS before a slot so the video is uploaded and
# processed by YouTube before the scheduled release.
SLOT_TIMES: tuple[tuple[str, datetime_time], ...] = (
    ("s1", datetime_time(7, 17)),
    ("s2", datetime_time(10, 47)),
    ("s3", datetime_time(13, 47)),
    ("s4", datetime_time(16, 47)),
    ("s5", datetime_time(19, 47)),
    ("s6", datetime_time(22, 17)),
)
LEAD_HOURS = 4
STANDBY_DELAY_HOURS = (0, 2, 3)  # rank 0 = owner, 1 = first standby, 2 = second standby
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
    return datetime.combine(day, dict(SLOT_TIMES)[name], tzinfo=INDIA)


def trigger_time(name: str, rank: int) -> datetime_time:
    """India wall-clock time at which a repository of this rank starts working on the slot."""
    start = datetime.combine(date(2000, 1, 1), dict(SLOT_TIMES)[name]) - timedelta(hours=LEAD_HOURS)
    return (start + timedelta(hours=STANDBY_DELAY_HOURS[rank])).time()


def cron_for(name: str, rank: int) -> str:
    when = trigger_time(name, rank)
    return f"{when.minute} {when.hour} * * *"


def all_crons() -> list[str]:
    """Every distinct schedule the workflow needs (identical in all three repositories)."""
    seen: list[str] = []
    for name, _ in SLOT_TIMES:
        for rank in range(3):
            cron = cron_for(name, rank)
            if cron not in seen:
                seen.append(cron)
    return seen


def roles_for_cron(cron: str) -> list[tuple[str, int]]:
    return [(name, rank) for name, _ in SLOT_TIMES for rank in range(3) if cron_for(name, rank) == cron.strip()]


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


def fetch_peer_bytes(repository: str, relative: str, token: str, *, session=None) -> tuple[str, bytes | None]:
    """('ok', bytes) | ('missing', None) | ('unknown', None): like fetch_peer_file for binary files."""
    import requests

    client = session or requests
    try:
        response = client.get(
            f"https://api.github.com/repos/{repository}/contents/{relative}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"},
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
        if peer == repository or not tokens.get(peer):
            continue
        status, blob = fetch_peer_bytes(peer, REGISTRY_FILE, tokens[peer], session=session)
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
        status, payload = fetch_peer_file(peer, WINDOWS_FILE, tokens[peer], session=session)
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


def fetch_peer_file(repository: str, relative: str, token: str, *, session=None) -> tuple[str, dict | None]:
    """('ok', payload) | ('missing', None) when the repository has no such file | ('unknown', None) on any failure."""
    import requests

    client = session or requests
    try:
        response = client.get(
            f"https://api.github.com/repos/{repository}/contents/{relative}",
            headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github.raw+json", "X-GitHub-Api-Version": "2022-11-28"},
            timeout=(8, 30),
        )
    except requests.RequestException:
        return "unknown", None
    if response.status_code == 404:
        return "missing", None
    if response.status_code != 200:
        return "unknown", None
    try:
        return "ok", json.loads(response.text)
    except json.JSONDecodeError:
        return "unknown", None


def peer_has_slot(repository: str, publish_at: str, token: str | None, *, session=None) -> str:
    """'yes' (receipt found), 'no' (verified no receipt) or 'unknown'."""
    if not token:
        return "unknown"
    verdicts = []
    for relative in RECEIPT_FILES:
        status, payload = fetch_peer_file(repository, relative, token, session=session)
        verdicts.append(status)
        if status == "ok" and isinstance(payload, dict) and _slot_filled(payload.get("entries", []), publish_at):
            return "yes"
    # A repository that has never uploaded has neither file; that is a verified "no".
    return "no" if all(v in ("ok", "missing") for v in verdicts) else "unknown"


def parse_tokens(raw: str | None) -> dict[str, str]:
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}


def decide(root: Path, repository: str, cron: str, *, now: datetime | None = None, tokens: dict[str, str] | None = None, session=None) -> Decision:
    fleet = load_fleet(root)
    if repository not in fleet:
        return Decision(False, "", -1, "", f"{repository} is not listed in fleet.json")
    today = (now or datetime.now(timezone.utc)).astimezone(INDIA).date()
    mine = [(name, rank) for name, rank in roles_for_cron(cron) if rank_in_slot(repository, name, fleet) == rank]
    if not mine:
        return Decision(False, "", -1, "", "this trigger belongs to another repository")
    name, rank = min(mine, key=lambda item: item[1])
    publish_at = publish_time(name, today).astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    if _slot_filled(own_entries(root), publish_at):
        return Decision(False, name, rank, publish_at, "this repository already uploaded the slot")
    if rank == 0:
        return Decision(True, name, rank, publish_at, "owner of the slot")
    tokens = tokens or {}
    for earlier in range(rank):
        peer = fleet[(slot_index(name) % len(fleet) + earlier) % len(fleet)]
        verdict = peer_has_slot(peer, publish_at, tokens.get(peer), session=session)
        if verdict == "yes":
            return Decision(False, name, rank, publish_at, f"{peer} already uploaded the slot")
        if verdict == "unknown":
            return Decision(False, name, rank, publish_at, f"cannot verify {peer}; standing down so the slot is not filled twice")
    return Decision(True, name, rank, publish_at, "owner(s) verified missing; taking over the slot")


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
        if peer == repository or not tokens.get(peer):
            continue
        status, remote = fetch_peer_file(peer, CONTENT_FILES[0], tokens[peer], session=session)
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
    decide_cmd.add_argument("--schedule", required=True)
    sync = sub.add_parser("sync-history", help="Merge peer originality ledgers into this repository's copy.")
    sync.add_argument("--project-root", default=".")
    sync.add_argument("--repository", default=os.environ.get("GITHUB_REPOSITORY", ""))
    sub.add_parser("crons", help="Print the schedule lines the workflow needs.")
    args = parser.parse_args(argv)
    if args.command == "crons":
        print("\n".join(all_crons()))
        return 0
    tokens = parse_tokens(os.environ.get("PEER_TOKENS"))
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
