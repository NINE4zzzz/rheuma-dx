"""Apply versioned SQL migrations with checksum tracking.

Usage::

    python -m src.db.migrate --status
    python -m src.db.migrate --apply
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.load_raw import get_engine
from src.utils.io import PROJECT_ROOT

MIGRATIONS_DIR = PROJECT_ROOT / "sql" / "migrations"
MIGRATION_TABLE = "public.schema_migrations"


def _migration_files(directory: Path = MIGRATIONS_DIR) -> list[Path]:
    return sorted(directory.glob("*.sql"))


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_migration_table(engine: Engine) -> None:
    with engine.begin() as conn:
        conn.execute(
            text(
                f"""
                CREATE TABLE IF NOT EXISTS {MIGRATION_TABLE} (
                    version    TEXT PRIMARY KEY,
                    checksum   TEXT NOT NULL,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
        )


def applied_migrations(engine: Engine) -> dict[str, str]:
    ensure_migration_table(engine)
    with engine.connect() as conn:
        rows = conn.execute(text(f"SELECT version, checksum FROM {MIGRATION_TABLE}")).fetchall()
    return {version: checksum for version, checksum in rows}


def migration_status(engine: Engine, directory: Path = MIGRATIONS_DIR) -> list[dict]:
    applied = applied_migrations(engine)
    status = []
    for path in _migration_files(directory):
        version = path.stem
        checksum = _checksum(path)
        if version not in applied:
            state = "pending"
        elif applied[version] == checksum:
            state = "applied"
        else:
            state = "checksum_mismatch"
        status.append({"version": version, "status": state, "checksum": checksum[:12]})
    return status


def apply_migrations(
    engine: Engine, directory: Path = MIGRATIONS_DIR, dry_run: bool = False
) -> list[dict]:
    applied = applied_migrations(engine)
    results = []
    for path in _migration_files(directory):
        version = path.stem
        checksum = _checksum(path)
        if version in applied:
            if applied[version] != checksum:
                raise RuntimeError(
                    f"Migration {version} changed after being applied; create a new migration instead."
                )
            results.append({"version": version, "status": "already_applied"})
            continue
        if dry_run:
            results.append({"version": version, "status": "pending"})
            continue
        sql = path.read_text(encoding="utf-8")
        with engine.begin() as conn:
            conn.exec_driver_sql(sql)
            conn.execute(
                text(
                    f"INSERT INTO {MIGRATION_TABLE} (version, checksum) VALUES (:version, :checksum)"
                ),
                {"version": version, "checksum": checksum},
            )
        results.append({"version": version, "status": "applied"})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="rheuma-dx SQL migrations")
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()
    engine = get_engine(args.database_url)
    if args.apply or args.dry_run:
        result = apply_migrations(engine, dry_run=args.dry_run)
    else:
        result = migration_status(engine)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
