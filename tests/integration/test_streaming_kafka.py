"""Kafka round-trip with the versioned lab-result schema (needs infrastructure)."""
from __future__ import annotations

import json
import os
import uuid

import pytest
from kafka import KafkaConsumer, KafkaProducer
from kafka.admin import KafkaAdminClient, NewTopic

from src.streaming.producer import make_event
from src.streaming.schemas import validate_event

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with Kafka running",
)


def _bootstrap() -> str:
    return os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


def _admin():
    try:
        return KafkaAdminClient(bootstrap_servers=_bootstrap(), request_timeout_ms=5000)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"Kafka not reachable: {exc}")


def test_lab_event_roundtrip_is_schema_valid() -> None:
    admin = _admin()
    topic = f"rheuma-test-{uuid.uuid4().hex[:8]}"
    admin.create_topics([NewTopic(name=topic, num_partitions=1, replication_factor=1)])
    producer = None
    consumer = None
    try:
        producer = KafkaProducer(
            bootstrap_servers=_bootstrap(),
            value_serializer=lambda value: json.dumps(value).encode("utf-8"),
            key_serializer=lambda key: str(key).encode("utf-8"),
        )
        row = {
            "patient_id": "P000001",
            "age": 45.0,
            "esr": 20.0,
            "crp": 5.0,
            "rf": 10.0,
            "anti_ccp": 1.0,
            "c3": 120.0,
            "c4": 30.0,
            "gender_male": 0.0,
            "hla_b27": 0.0,
            "ana": 1.0,
            "anti_ro": 0.0,
            "anti_la": 0.0,
            "anti_dsdna": 0.0,
            "anti_sm": 0.0,
            "age_group": 1.0,
            "crp_esr_ratio": 0.25,
            "inflammation_index": 1.0,
            "rf_ccp_ratio": 5.0,
            "complement_ratio": 4.0,
            "autoantibody_burden": 1.0,
            "n_missing": 0.0,
            "feature_timestamp": "2024-12-31T00:00:00+00:00",
        }
        event = make_event(row)
        assert validate_event(event) == []
        producer.send(topic, key=event["patient_id"], value=event)
        producer.flush(timeout=10)

        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=_bootstrap(),
            group_id=f"test-{uuid.uuid4().hex[:8]}",
            auto_offset_reset="earliest",
            consumer_timeout_ms=10000,
            value_deserializer=lambda value: json.loads(value.decode("utf-8")),
        )
        received = next(iter(consumer)).value
        assert received["event_id"] == event["event_id"]
        assert validate_event(received) == []
    finally:
        if consumer is not None:
            consumer.close()
        if producer is not None:
            producer.close()
        admin.delete_topics([topic])
        admin.close()
