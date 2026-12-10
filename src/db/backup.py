"""PostgreSQL backup and retention helpers.

Usage::

    python -m src.db.backup --output-dir backups --keep-days 7
"""
from __future__ import annotations

import argparse
import gzip
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path


def prune_backups(output_dir: Path, keep_days: int, now: datetime | None = None) -> list[Path]:
    """Delete backup files older than ``keep_days`` and return the removed paths."""
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=keep_days)
    removed: list[Path] = []
    for path in sorted(Path(output_dir).glob("rheuma-*.sql.gz")):
        modified = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        if modified < cutoff:
            path.unlink()
            removed.append(path)
    return removed


def backup_postgres(
    output_dir: Path,
    container: str = "rheuma-dx-postgres-1",
    user: str = "rheuma",
    database: str = "rheuma",
    keep_days: int = 7,
) -> Path:
    """Stream ``pg_dump`` from the Postgres container into a gzip file."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = output_dir / f"rheuma-{stamp}.sql.gz"
    command = ["docker", "exec", container, "pg_dump", "-U", user, "-d", database]
    process = subprocess.run(command, capture_output=True)
    if process.returncode != 0:
        raise RuntimeError(process.stderr.decode("utf-8", "replace"))
    with gzip.open(target, "wb") as handle:
        handle.write(process.stdout)
    prune_backups(output_dir, keep_days)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Backup Postgres with retention.")
    parser.add_argument("--output-dir", type=Path, default=Path("backups"))
    parser.add_argument("--keep-days", type=int, default=7)
    parser.add_argument("--container", default="rheuma-dx-postgres-1")
    parser.add_argument("--user", default="rheuma")
    parser.add_argument("--database", default="rheuma")
    args = parser.parse_args()
    path = backup_postgres(
        args.output_dir, args.container, args.user, args.database, args.keep_days
    )
    print(path)


if __name__ == "__main__":
    main()
