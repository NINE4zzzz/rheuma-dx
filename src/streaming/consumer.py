"""Kafka consumer with at-least-once processing and idempotent writes.

Offsets are committed **only after** the prediction row and the feature-store
upsert are durably written.  Re-delivery is safe: predictions are keyed by
``event_id`` (ON CONFLICT DO NOTHING) and feature history has a unique
``event_id``.  Poison messages are retried, then routed to the dead-letter topic.

Usage::

    python -m src.streaming.consumer --max-messages 100
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone

from dotenv import load_dotenv
from kafka import KafkaConsumer, KafkaProducer
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.api.deps import get_model_service
from src.data.load_raw import get_engine
from src.streaming import topics
from src.utils.logging import get_logger

logger = get_logger(__name__)
MAX_ATTEMPTS = 3


def handle_event(event: dict, service, engine: Engine, redis_client=None) -> dict:
    """Predict one event and persist prediction + features atomically in Postgres."""
    result = service.predict_patient(event["features"])
    event_id = event["event_id"]
    patient_id = event["patient_id"]
    occurred_at = event.get("occurred_at") or datetime.now(timezone.utc).isoformat()
    payload = json.dumps(event["features"], default=str)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                INSERT INTO predictions.patient_predictions
                    (event_id, patient_id, predicted_class, probabilities, top3,
                     urgent, model_version)
                VALUES (:event_id, :patient_id, :predicted_class, CAST(:probabilities AS jsonb),
                        CAST(:top3 AS jsonb), :urgent, :model_version)
                ON CONFLICT (event_id) DO NOTHING
                """
            ),
            {
                "event_id": event_id,
                "patient_id": patient_id,
                "predicted_class": result["predicted_class"],
                "probabilities": json.dumps({t["class_id"]: t["probability"] for t in result["top3"]}),
                "top3": json.dumps(result["top3"]),
                "urgent": result["urgent"],
                "model_version": result["model_version"],
            },
        )
        conn.execute(
            text("SELECT fs.upsert_features(:entity, CAST(:payload AS jsonb), :ts, :event_id)"),
            {
                "entity": patient_id,
                "payload": payload,
                "ts": occurred_at,
                "event_id": event_id,
            },
        )
    if redis_client is not None:
        key = f"fs:{patient_id}"
        redis_client.hset(
            key,
            mapping={
                "_payload": payload,
                "_feature_timestamp": str(occurred_at),
                "_prediction": json.dumps(result, default=str),
            },
        )
        redis_client.expire(key, 3600)
    return result


def dead_letter(producer: KafkaProducer, event: dict, error: Exception) -> None:
    producer.send(
        topics.topic_dead_letter(),
        key=event.get("patient_id", "unknown"),
        value={**event, "error": str(error), "failed_at": datetime.now(timezone.utc).isoformat()},
    )
    producer.flush()


def run(
    max_messages: int | None = None,
    bootstrap: str | None = None,
    redis_client=None,
    service=None,
    engine: Engine | None = None,
) -> int:
    """Consume events until ``max_messages`` have been committed (or forever)."""
    bootstrap = bootstrap or topics.bootstrap_servers()
    engine = engine or get_engine()
    service = service or get_model_service()
    consumer = KafkaConsumer(
        topics.topic_raw(),
        bootstrap_servers=bootstrap,
        group_id=topics.consumer_group(),
        enable_auto_commit=False,
        auto_offset_reset="earliest",
        value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        max_poll_records=20,
    )
    dlq = KafkaProducer(
        bootstrap_servers=bootstrap,
        value_serializer=lambda v: json.dumps(v, default=str).encode("utf-8"),
        key_serializer=lambda k: str(k).encode("utf-8"),
    )
    processed = 0
    try:
        for message in consumer:
            event = message.value
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    handle_event(event, service, engine, redis_client)
                    consumer.commit()
                    processed += 1
                    logger.info(
                        "processed event_id=%s patient=%s (%d)",
                        event.get("event_id"),
                        event.get("patient_id"),
                        processed,
                    )
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.warning("attempt %d/%d failed: %s", attempt, MAX_ATTEMPTS, exc)
                    if attempt == MAX_ATTEMPTS:
                        dead_letter(dlq, event, exc)
                        consumer.commit()
                        logger.error("event_id=%s sent to DLQ", event.get("event_id"))
            if max_messages and processed >= max_messages:
                break
    finally:
        consumer.close()
        dlq.close()
    return processed


def main() -> None:
    parser = argparse.ArgumentParser(description="Consume lab results and persist predictions")
    parser.add_argument("--max-messages", type=int, default=None)
    args = parser.parse_args()
    load_dotenv()
    redis_client = None
    try:
        import redis

        redis_client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
        redis_client.ping()
    except Exception:  # noqa: BLE001
        logger.warning("Redis unavailable; continuing with Postgres only")
        redis_client = None
    n = run(max_messages=args.max_messages, redis_client=redis_client)
    logger.info("Consumer finished after %d messages", n)


if __name__ == "__main__":
    main()
