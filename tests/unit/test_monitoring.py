"""Tests for drift detection and the Kafka lag exporter format."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.monitoring.drift import (
    compute_drift,
    feature_drift,
    psi_categorical,
    psi_numeric,
    to_prometheus,
)
from src.monitoring.kafka_lag import to_prometheus as lag_to_prometheus


def test_psi_numeric_is_zero_for_identical_distribution() -> None:
    values = np.random.default_rng(0).normal(size=500)
    assert psi_numeric(values, values) < 1e-6


def test_psi_numeric_detects_shift() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 500)
    current = rng.normal(2, 1, 500)
    assert psi_numeric(reference, current) > 0.2


def test_psi_categorical_detects_new_distribution() -> None:
    reference = pd.Series(["a"] * 80 + ["b"] * 20)
    same = pd.Series(["a"] * 80 + ["b"] * 20)
    shifted = pd.Series(["a"] * 20 + ["b"] * 80)
    assert psi_categorical(reference, same) < 1e-6
    assert psi_categorical(reference, shifted) > 0.2


def test_feature_drift_labels_severity() -> None:
    rng = np.random.default_rng(2)
    values = rng.normal(size=300)
    stable = feature_drift(pd.Series(values), pd.Series(values))
    drifted = feature_drift(pd.Series(values), pd.Series(values + 3))
    assert stable["severity"] == "stable"
    assert drifted["severity"] == "drift"
    assert drifted["ks_p_value"] < 0.05


def test_compute_drift_marks_shifted_feature() -> None:
    rng = np.random.default_rng(3)
    reference = pd.DataFrame({"age": rng.normal(45, 10, 300), "crp": rng.normal(5, 2, 300)})
    current = reference.copy()
    current["crp"] = current["crp"] + 10
    report = compute_drift(reference, current)
    assert "crp" in report["drifted_features"]
    assert report["overall_status"] == "drift"
    assert report["max_psi"] > 0.2


def test_drift_prometheus_export() -> None:
    rng = np.random.default_rng(4)
    reference = pd.DataFrame({"age": rng.normal(45, 10, 100)})
    report = compute_drift(reference, reference)
    text = to_prometheus(report)
    assert "rheuma_drift_psi" in text
    assert "rheuma_drift_max_psi" in text


def test_kafka_lag_prometheus_export() -> None:
    report = {
        "partitions": [{"topic": "t", "partition": 0, "lag": 12}],
        "total_lag": 12,
        "dlq_depth": 2,
    }
    text = lag_to_prometheus(report)
    assert 'rheuma_kafka_consumer_lag{topic="t",partition="0"} 12' in text
    assert "rheuma_kafka_dlq_depth 2" in text
