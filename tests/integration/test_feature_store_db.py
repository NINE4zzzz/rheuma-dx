"""Integration tests against the real Postgres + Redis stack.

Skipped unless ``RUN_INTEGRATION=1`` and the services are reachable::

    docker compose -f deployment/docker-compose.yml up -d postgres redis
    $env:RUN_INTEGRATION='1'; pytest tests/integration/test_feature_store_db.py
"""
from __future__ import annotations

import os

import pytest
import redis
from sqlalchemy import text

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with Postgres/Redis running",
)

ENTITY = "TEST-P1"
EVENT = "test-evt-0001"


@pytest.fixture()
def store():
    from src.data.load_raw import get_engine
    from src.features.feature_store import FeatureStore

    engine = get_engine()
    client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    client.ping()
    with engine.begin() as conn:
        conn.execute(text("SELECT fs.upsert_features(:e, CAST(:p AS jsonb), :ts, :ev)"),
                     {"e": ENTITY, "p": '{"age": 42, "rf": 12.0}', "ts": "2024-01-01T00:00:00Z", "ev": EVENT})
    yield FeatureStore(engine, client)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM fs.patient_features_history WHERE entity_id = :e"), {"e": ENTITY})
        conn.execute(text("DELETE FROM fs.patient_features WHERE entity_id = :e"), {"e": ENTITY})
        conn.execute(text("DELETE FROM predictions.patient_predictions WHERE patient_id = :e"), {"e": ENTITY})
    client.delete(f"fs:{ENTITY}")


def test_offline_current_and_point_in_time(store) -> None:
    current = store.get_offline(ENTITY)
    assert current["age"] == 42
    assert store.get_offline(ENTITY, as_of="2023-12-31T00:00:00Z") is None
    assert store.get_offline(ENTITY, as_of="2024-06-01T00:00:00Z")["rf"] == 12.0


def test_duplicate_event_is_ignored(store) -> None:
    before = store.get_offline(ENTITY)
    store.upsert(ENTITY, {"age": 999}, timestamp="2025-01-01T00:00:00Z", event_id=EVENT)
    assert store.get_offline(ENTITY) == before


def test_new_event_updates_current_but_keeps_history(store) -> None:
    store.upsert(ENTITY, {"age": 50}, timestamp="2024-06-01T00:00:00Z", event_id="test-evt-0002")
    assert store.get_offline(ENTITY)["age"] == 50
    assert store.get_offline(ENTITY, as_of="2024-03-01T00:00:00Z")["age"] == 42
    assert store.get_offline(ENTITY, as_of="2024-01-01T00:00:00Z")["age"] == 42
