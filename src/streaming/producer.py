"""Kafka producer: publishes feature events from Postgres to ``lab.results.raw``.

The producer is asynchronous (``KafkaProducer.send`` returns a future), keyed by
``patient_id`` for per-patient ordering, idempotent (``enable_idempotence``) and
retries transient failures.  Event ids are deterministic so a replayed batch is
de-duplicated downstream.

Usage::

    python -m src.streaming.producer --limit 500
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from typing import Any, Iterable

import pandas as pd
from dotenv import load_dotenv
from kafka import KafkaProducer
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.load_raw import get_engine
from src.streaming import schemas, topics
from src.utils.logging import get_logger

logger = get_logger(__name__)
EXCLUDED = {"disease", "split", "feature_timestamp"}


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, float) and pd.isna(value):
        return None
    if pd.isna(value):
        return None
    if hasattr(value, "isoformat"):
        return value.isoformat()
    return value


def make_event(row: pd.Series | dict) -> dict:
    """Build an idempotent lab-result event from one feature row."""
    data = dict(row)
    occurred_at = _jsonable(data.get("feature_timestamp")) or datetime.now(timezone.utc).isoformat()
    event_id = hashlib.sha256(f"{data['patient_id']}|{occurred_at}".encode()).hexdigest()[:32]
    features = {k: _jsonable(v) for k, v in data.items() if k not in EXCLUDED and k != "patient_id"}
    return {
        "event_id": event_id,
        "event_type": "lab.result.features",
        "schema_version": "1.0",
        "patient_id": str(data["patient_id"]),
        "occurred_at": occurred_at,
        "features": features,
    }


def fetch_rows(engine: Engine, limit: int | None = None) -> pd.DataFrame:
    """Read feature rows (ordered) from Postgres."""
    query = "SELECT * FROM features.patient_features ORDER BY patient_id"
    params: dict = {}
    if limit:
        query += " LIMIT :limit"
        params["limit"] = limit
    with engine.connect() as conn:
        return pd.read_sql(text(query), conn, params=params)


class LabResultProducer:
    """Thin wrapper around :class:`kafka.KafkaProducer`."""

    def __init__(self, bootstrap: str | None = None, retries: int = 5) -> None:
        self.topic = topics.topic_raw()
        self.schema_id = schemas.ensure_registered("lab-results-value")
        self.producer = KafkaProducer(
            bootstrap_servers=bootstrap or topics.bootstrap_servers(),
            value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
            key_serializer=lambda k: str(k).encode("utf-8"),
            acks="all",
            retries=retries,
            linger_ms=20,
            enable_idempotence=True,
        )

    def send(self, event: dict):
        """Validate, then asynchronously send one event; returns the Kafka future."""
        schemas.assert_valid_event(event, "lab-results-value")
        return self.producer.send(self.topic, key=event["patient_id"], value=event)

    def send_many(self, events: Iterable[dict], timeout: float = 60.0) -> int:
        """Send a batch asynchronously, then wait for all acknowledgements."""
        futures = [self.send(event) for event in events]
        self.producer.flush(timeout=timeout)
        sent = 0
        for future in futures:
            metadata = future.get(timeout=timeout)
            sent += 1
            logger.debug("acked %s partition=%s offset=%s", metadata.topic, metadata.partition, metadata.offset)
        return sent

    def close(self) -> None:
        self.producer.flush()
        self.producer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish lab results to Kafka")
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument("--repeat", type=int, default=1, help="replay the batch N times (idempotency demo)")
    args = parser.parse_args()

    load_dotenv()
    engine = get_engine()
    rows = fetch_rows(engine, args.limit)
    events = [make_event(row) for _, row in rows.iterrows()]
    producer = LabResultProducer()
    try:
        total = 0
        for i in range(args.repeat):
            total += producer.send_many(events)
            logger.info("batch %d/%d sent (%d events)", i + 1, args.repeat, len(events))
            time.sleep(0.2)
        logger.info("Sent %d events to %s", total, producer.topic)
    finally:
        producer.close()


if __name__ == "__main__":
    main()
