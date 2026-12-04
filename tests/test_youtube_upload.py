from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from PIL import Image

from phonics_engine.youtube_upload import (
    APPROVED_VIDEO_TITLES,
    YOUTUBE_MANAGE_SCOPE,
    YOUTUBE_SCOPES,
    YOUTUBE_THUMBNAIL_MAX_BYTES,
    YOUTUBE_UPLOAD_SCOPE,
    _metadata,
    _normalise_publish_at,
    _prepare_thumbnail_for_upload,
    _read_upload_history,
    _record_upload,
    scheduled_slot,
)


def test_upload_metadata_comes_from_the_title_and_description_files() -> None:
    manifest = {"plan_signature": "abcdef0123456789", "scenes": [{"letter": "A", "object": "Apple"}, {"letter": "B", "object": "Butterfly"}]}
    root = Path(__file__).resolve().parents[1]

    title, description, tags = _metadata(manifest, root=root)

    assert len(title) <= 100
    assert title in (root / "titles.txt").read_text(encoding="utf-8").splitlines()
    assert description.startswith((root / "description.txt").read_text(encoding="utf-8").strip())
    assert "In this video: A for Apple \u00b7 B for Butterfly" in description
    assert description.endswith("parents, please watch along.")
    assert "phonics song" in tags
    assert YOUTUBE_UPLOAD_SCOPE == "https://www.googleapis.com/auth/youtube.upload"
    assert YOUTUBE_MANAGE_SCOPE == "https://www.googleapis.com/auth/youtube.force-ssl"
    assert YOUTUBE_SCOPES == (YOUTUBE_UPLOAD_SCOPE, YOUTUBE_MANAGE_SCOPE)


def test_built_in_fallback_titles_are_used_when_the_file_is_missing(tmp_path) -> None:
    assert _metadata({"scenes": []}, root=tmp_path)[0] in APPROVED_VIDEO_TITLES


def test_upload_receipt_is_mirrored_and_idempotent(tmp_path) -> None:
    receipt = {"plan_signature": "abc123", "video_id": "video123"}
    _record_upload(tmp_path, receipt)
    _record_upload(tmp_path, receipt)

    entries = _read_upload_history(tmp_path)
    assert entries == [receipt]
    assert json.loads((tmp_path / ".phonics_work" / "youtube_upload_history.backup.json").read_text())["entries"]


def test_upload_history_never_silently_resets_when_both_copies_are_bad(tmp_path) -> None:
    work = tmp_path / ".phonics_work"
    work.mkdir()
    (work / "youtube_upload_history.json").write_text("bad")
    (work / "youtube_upload_history.backup.json").write_text("bad")

    with pytest.raises(RuntimeError, match="refusing"):
        _read_upload_history(tmp_path)


def test_scheduled_slots_are_exact_india_and_us_times_in_utc() -> None:
    now = datetime(2026, 8, 11, 0, 0, tzinfo=timezone.utc)   # 11 Aug in India, still 10 Aug (20:00) in New York

    assert scheduled_slot("s1", now=now) == "2026-08-11T03:00:00Z"   # 08:30 India
    assert scheduled_slot("s2", now=now) == "2026-08-11T07:30:00Z"   # 13:00 India
    assert scheduled_slot("s3", now=now) == "2026-08-11T12:30:00Z"   # 18:00 India
    assert scheduled_slot("s4", now=now) == "2026-08-10T19:30:00Z"   # 15:30 New York (summer time)
    assert scheduled_slot("s5", now=now) == "2026-08-10T22:30:00Z"   # 18:30 New York (summer time)
    assert _normalise_publish_at("2026-08-11T07:17:00+05:30") == "2026-08-11T01:47:00Z"


def test_github_workflow_runs_the_fleet_schedule_and_the_authorization_check() -> None:
    workflow = Path(".github/workflows/generate-and-upload.yml").read_text(encoding="utf-8")

    assert workflow.count("- cron:") == 1 and "failover decide" in workflow
    assert "Verify unattended YouTube authorization before rendering" in workflow


def test_upload_receipt_rejects_two_videos_for_one_scheduled_slot(tmp_path) -> None:
    first = {
        "plan_signature": "first",
        "video_id": "video-one",
        "scheduled_publish_at": "2026-08-12T02:47:00Z",
    }
    second = {
        "plan_signature": "second",
        "video_id": "video-two",
        "scheduled_publish_at": "2026-08-12T02:47:00Z",
    }

    _record_upload(tmp_path, first)
    _record_upload(tmp_path, second)

    assert _read_upload_history(tmp_path) == [first]


def test_oversized_thumbnail_is_compressed_without_changing_source(tmp_path) -> None:
    source = tmp_path / "large.png"
    image = Image.effect_noise((2400, 1350), 100).convert("RGB")
    image.save(source, "PNG")
    original_size = source.stat().st_size
    assert original_size > YOUTUBE_THUMBNAIL_MAX_BYTES

    prepared = _prepare_thumbnail_for_upload(source, tmp_path / "prepared")

    assert prepared != source
    assert prepared.suffix == ".jpg"
    assert prepared.stat().st_size < YOUTUBE_THUMBNAIL_MAX_BYTES
    assert source.stat().st_size == original_size
