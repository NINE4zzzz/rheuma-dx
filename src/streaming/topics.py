"""Kafka topic names (overridable through the environment)."""
from __future__ import annotations

import os


def topic_raw() -> str:
    return os.getenv("KAFKA_TOPIC_RAW", "lab.results.raw")


def topic_features() -> str:
    return os.getenv("KAFKA_TOPIC_FEATURES", "lab.results.features")


def topic_predictions() -> str:
    return os.getenv("KAFKA_TOPIC_PREDICTIONS", "predictions")


def topic_dead_letter() -> str:
    return os.getenv("KAFKA_TOPIC_DLQ", "lab.results.dlq")


def bootstrap_servers() -> str:
    return os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")


def consumer_group() -> str:
    return os.getenv("KAFKA_CONSUMER_GROUP", "rheuma-consumer")
