"""Unit tests for the feature-store Python API (Redis double + mocked SQL)."""
from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import MagicMock

import pytest

from src.features.feature_store import FeatureStore, InMemoryRedis


def test_in_memory_redis_roundtrip() -> None:
    client = InMemoryRedis()
    assert client.hset("fs:P1", mapping={"age": "45", "rf": "32"}) == 2
    assert client.hgetall("fs:P1") == {"age": "45", "rf": "32"}
    assert client.expire("fs:P1", 60) is True
    assert client.delete("fs:P1") == 1
    assert client.hgetall("fs:P1") == {}


def test_get_online_prefers_payload() -> None:
    client = InMemoryRedis()
    client.hset("fs:P1", mapping={"_payload": '{"age": 45, "ana": 1}', "age": "45"})
    store = FeatureStore(engine=MagicMock(), redis_client=client)
    assert store.get_online("P1") == {"age": 45, "ana": 1}
    assert store.get_online("missing") is None


def test_get_online_without_redis_raises() -> None:
    store = FeatureStore(engine=MagicMock(), redis_client=None)
    with pytest.raises(RuntimeError):
        store.get_online("P1")


def test_materialize_pushes_payloads_to_redis() -> None:
    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    ts = datetime(2024, 12, 31, tzinfo=timezone.utc)
    conn.execute.return_value.fetchall.return_value = [("P1", {"age": 45, "rf": 32.0}, ts)]
    client = InMemoryRedis()
    store = FeatureStore(engine=engine, redis_client=client, ttl=120)
    assert store.materialize(["P1"]) == 1
    entry = client.hgetall("fs:P1")
    assert entry["age"] == "45"
    assert '"age": 45' in entry["_payload"]
    assert entry["_feature_timestamp"] == ts.isoformat()


def test_materialize_without_redis_raises() -> None:
    store = FeatureStore(engine=MagicMock(), redis_client=None)
    with pytest.raises(RuntimeError):
        store.materialize()


def test_upsert_executes_sql_function() -> None:
    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    store = FeatureStore(engine=engine, redis_client=InMemoryRedis())
    store.upsert("P1", {"age": 45, "rf": 32.0}, event_id="evt-1")
    assert conn.execute.call_count == 1
    params = conn.execute.call_args.args[1]
    assert params["entity_id"] == "P1"
    assert params["event_id"] == "evt-1"
    assert '"age": 45' in params["payload"]


def test_get_offline_current_and_as_of() -> None:
    engine = MagicMock()
    conn = engine.connect.return_value.__enter__.return_value
    conn.execute.return_value.scalar.return_value = {"age": 45}
    store = FeatureStore(engine=engine, redis_client=InMemoryRedis())
    assert store.get_offline("P1") == {"age": 45}
    assert store.get_offline("P1", as_of="2024-12-30T00:00:00Z") == {"age": 45}
    assert conn.execute.call_count == 2
