"""Tests for the Postgres backup retention helper."""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

from src.db.backup import prune_backups


def _touch(path, when: datetime) -> None:
    path.write_bytes(b"backup")
    stamp = when.timestamp()
    os.utime(path, (stamp, stamp))


def test_prune_backups_removes_only_old_files(tmp_path) -> None:
    now = datetime(2026, 1, 10, tzinfo=timezone.utc)
    old = tmp_path / "rheuma-old.sql.gz"
    fresh = tmp_path / "rheuma-fresh.sql.gz"
    other = tmp_path / "notes.txt"
    _touch(old, now - timedelta(days=10))
    _touch(fresh, now - timedelta(days=1))
    _touch(other, now - timedelta(days=100))

    removed = prune_backups(tmp_path, keep_days=7, now=now)

    assert removed == [old]
    assert not old.exists()
    assert fresh.exists()
    assert other.exists()


def test_prune_backups_empty_directory(tmp_path) -> None:
    assert prune_backups(tmp_path, keep_days=7) == []
