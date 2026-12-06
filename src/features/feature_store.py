"""Feature store with an offline (Postgres) and an online (Redis) layer.

Offline:
    * ``fs.patient_features`` -- wide current values for 8 typed features + JSON payload
    * ``fs.patient_features_history`` -- append-only history for point-in-time reads
    * SQL functions ``fs.upsert_features``, ``fs.get_features_as_of``, ``fs.backfill``

Online:
    * Redis hashes ``fs:<entity_id>`` with a TTL, written by :meth:`FeatureStore.materialize`

Example::

    fs = FeatureStore(engine, redis.Redis.from_url(REDIS_URL))
    fs.materialize(["P000001"])
    fs.get_online("P000001")
    fs.get_offline("P000001", as_of="2024-12-30T00:00:00Z")
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.utils.logging import get_logger

logger = get_logger(__name__)
KEY_PREFIX = "fs:"
DEFAULT_TTL = 3600


class InMemoryRedis:
    """Minimal Redis-compatible test double (hash + expiry only)."""

    def __init__(self) -> None:
        self._data: dict[str, dict[str, str]] = {}

    def hset(self, key: str, mapping: dict[str, str] | None = None, **kwargs: str) -> int:
        fields = dict(mapping or {})
        fields.update(kwargs)
        bucket = self._data.setdefault(key, {})
        created = sum(1 for k in fields if k not in bucket)
        for k, v in fields.items():
            bucket[str(k)] = str(v)
        return created

    def hgetall(self, key: str) -> dict[str, str]:
        return dict(self._data.get(key, {}))

    def expire(self, key: str, ttl: int) -> bool:  # noqa: ARG002 - TTL not simulated
        return key in self._data

    def delete(self, *keys: str) -> int:
        removed = 0
        for key in keys:
            removed += int(self._data.pop(key, None) is not None)
        return removed

    def ping(self) -> bool:
        return True


class FeatureStore:
    """Offline/online feature store facade."""

    def __init__(
        self,
        engine: Engine,
        redis_client: Any | None = None,
        ttl: int = DEFAULT_TTL,
        prefix: str = KEY_PREFIX,
    ) -> None:
        self.engine = engine
        self.redis = redis_client
        self.ttl = ttl
        self.prefix = prefix

    # -- offline -----------------------------------------------------------
    def upsert(
        self,
        entity_id: str,
        features: dict[str, Any],
        timestamp: datetime | str | None = None,
        event_id: str | None = None,
    ) -> None:
        """Insert a feature snapshot (history + current) in one SQL function call."""
        ts = timestamp or datetime.now(timezone.utc)
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    "SELECT fs.upsert_features("
                    ":entity_id, CAST(:payload AS jsonb), :ts, :event_id)"
                ),
                {
                    "entity_id": entity_id,
                    "payload": json.dumps(features, default=str),
                    "ts": ts,
                    "event_id": event_id,
                },
            )

    def get_offline(self, entity_id: str, as_of: datetime | str | None = None) -> dict | None:
        """Current payload, or the payload as it was at ``as_of`` (point-in-time)."""
        with self.engine.connect() as conn:
            if as_of is None:
                row = conn.execute(
                    text("SELECT payload FROM fs.patient_features WHERE entity_id = :e"),
                    {"e": entity_id},
                ).scalar()
            else:
                row = conn.execute(
                    text("SELECT fs.get_features_as_of(:e, :ts)"),
                    {"e": entity_id, "ts": as_of},
                ).scalar()
        return _as_dict(row)

    def get_online(self, entity_id: str) -> dict | None:
        """Low-latency lookup from Redis (``None`` on a cache miss)."""
        if self.redis is None:
            raise RuntimeError("Redis client is not configured")
        raw = self.redis.hgetall(self.prefix + entity_id)
        if not raw:
            return None
        data = {_decode(k): _decode(v) for k, v in raw.items()}
        if "_payload" in data:
            return json.loads(data["_payload"])
        return {k: v for k, v in data.items() if not k.startswith("_")}

    # -- online ------------------------------------------------------------
    def materialize(self, entity_ids: list[str] | None = None, ttl: int | None = None) -> int:
        """Copy offline payloads into Redis with a TTL; returns the number written."""
        if self.redis is None:
            raise RuntimeError("Redis client is not configured")
        ttl = ttl or self.ttl
        with self.engine.begin() as conn:
            rows = conn.execute(
                text(
                    "SELECT entity_id, payload, feature_timestamp "
                    "FROM fs.materialize(CAST(:ids AS text[]))"
                ),
                {"ids": entity_ids},
            ).fetchall()
        for entity_id, payload, ts in rows:
            payload = _as_dict(payload) or {}
            fields = {k: _stringify(v) for k, v in payload.items()}
            fields["_payload"] = json.dumps(payload, default=str)
            fields["_feature_timestamp"] = ts.isoformat() if ts is not None else ""
            key = self.prefix + entity_id
            self.redis.hset(key, mapping=fields)
            self.redis.expire(key, ttl)
        logger.info("Materialised %d entities into Redis (ttl=%ds)", len(rows), ttl)
        return len(rows)


def _as_dict(value: Any) -> dict | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    if isinstance(value, (str, bytes)):
        return json.loads(value)
    return dict(value)


def _stringify(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value, default=str)
    return "" if value is None else str(value)


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)
