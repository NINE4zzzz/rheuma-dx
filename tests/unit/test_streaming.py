"""Tests for streaming event construction and idempotent persistence."""
from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np

from src.streaming.consumer import handle_event
from src.streaming.producer import make_event


def _row() -> dict:
    return {
        "patient_id": "P000001",
        "age": 45.0,
        "rf": 32.0,
        "esr": np.nan,
        "disease": "rheumatoid_arthritis",
        "split": "train",
        "feature_timestamp": "2024-12-31T00:00:00+00:00",
    }


def test_make_event_is_deterministic() -> None:
    first = make_event(_row())
    second = make_event(_row())
    assert first["event_id"] == second["event_id"]
    assert first["patient_id"] == "P000001"


def test_make_event_excludes_target_and_split() -> None:
    event = make_event(_row())
    assert "disease" not in event["features"]
    assert "split" not in event["features"]
    assert "feature_timestamp" not in event["features"]
    assert event["features"]["esr"] is None
    assert event["features"]["age"] == 45.0


def test_handle_event_persists_prediction_and_features() -> None:
    engine = MagicMock()
    conn = engine.begin.return_value.__enter__.return_value
    service = MagicMock()
    service.predict_feature_vector.return_value = {
        "predicted_class": "control",
        "predicted_disease": "Control",
        "probability": 0.9,
        "top3": [{"class_id": "control", "disease": "Control", "probability": 0.9}],
        "urgent": False,
        "urgent_reason": "",
        "model_version": "test",
        "shap_top_features": [],
    }
    redis_client = MagicMock()
    event = make_event(_row())

    result = handle_event(event, service, engine, redis_client)

    assert result["predicted_class"] == "control"
    assert conn.execute.call_count == 2
    prediction_params = conn.execute.call_args_list[0].args[1]
    assert prediction_params["event_id"] == event["event_id"]
    assert prediction_params["patient_id"] == "P000001"
    fs_params = conn.execute.call_args_list[1].args[1]
    assert fs_params["event_id"] == event["event_id"]
    redis_client.hset.assert_called_once()
    redis_client.expire.assert_called_once()
