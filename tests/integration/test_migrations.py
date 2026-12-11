"""Migration runner against the real Postgres (skipped without infrastructure)."""
from __future__ import annotations

import os

import pytest

from src.data.load_raw import get_engine
from src.db.migrate import apply_migrations, migration_status

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with Postgres running",
)


def test_migrations_are_applied_and_idempotent(tmp_path) -> None:
    engine = get_engine()
    status = migration_status(engine)
    assert status
    assert {entry["status"] for entry in status} <= {"applied", "pending"}

    first = apply_migrations(engine)
    assert all(entry["status"] in {"applied", "already_applied"} for entry in first)
    assert all(entry["status"] == "applied" for entry in migration_status(engine))

    second = apply_migrations(engine)
    assert all(entry["status"] == "already_applied" for entry in second)


def test_checksum_mismatch_is_rejected(tmp_path) -> None:
    engine = get_engine()
    migration = tmp_path / "9999_test_migration.sql"
    migration.write_text("CREATE TABLE IF NOT EXISTS public.migration_test (id int);", encoding="utf-8")
    first = apply_migrations(engine, directory=tmp_path)
    assert first == [{"version": "9999_test_migration", "status": "applied"}]
    migration.write_text("CREATE TABLE IF NOT EXISTS public.migration_test (id bigint);", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after being applied"):
        apply_migrations(engine, directory=tmp_path)
    with engine.begin() as conn:
        conn.exec_driver_sql("DROP TABLE IF EXISTS public.migration_test")
        conn.exec_driver_sql("DELETE FROM public.schema_migrations WHERE version = '9999_test_migration'")
