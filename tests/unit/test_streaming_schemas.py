"""Tests for versioned streaming event contracts."""
from __future__ import annotations

from copy import deepcopy

from src.streaming.schema_registry import SchemaRegistryClient
from src.streaming.schemas import (
    check_compatibility,
    load_local_schema,
    validate_event,
    validate_instance,
)


def _event() -> dict:
    return {
        "event_id": "a" * 32,
        "event_type": "lab.result.features",
        "schema_version": "1.0",
        "patient_id": "P000001",
        "occurred_at": "2024-12-31T00:00:00+00:00",
        "features": {"age": 45.0, "esr": None, "hla_b27": 1.0},
    }


def test_valid_event_passes() -> None:
    assert validate_event(_event()) == []


def test_missing_required_field_is_rejected() -> None:
    event = _event()
    del event["patient_id"]
    errors = validate_event(event)
    assert any("patient_id" in error for error in errors)


def test_wrong_feature_type_is_rejected() -> None:
    event = _event()
    event["features"]["age"] = "forty-five"
    errors = validate_event(event)
    assert any("features.age" in error for error in errors)


def test_unknown_top_level_field_is_rejected() -> None:
    event = _event()
    event["unexpected"] = True
    errors = validate_event(event)
    assert any("unexpected" in error for error in errors)


def test_event_id_pattern() -> None:
    event = _event()
    event["event_id"] = "not-a-hash"
    assert any("pattern" in error for error in validate_event(event))


def test_compatibility_accepts_additive_optional_field() -> None:
    old = load_local_schema("lab-results-value")
    new = deepcopy(old)
    new["properties"]["source"] = {"type": "string"}
    assert check_compatibility(old, new)["compatible"] is True


def test_compatibility_rejects_new_required_field() -> None:
    old = load_local_schema("lab-results-value")
    new = deepcopy(old)
    new["required"].append("source")
    new["properties"]["source"] = {"type": "string"}
    result = check_compatibility(old, new)
    assert result["compatible"] is False
    assert any("required" in error for error in result["errors"])


def test_compatibility_rejects_type_narrowing() -> None:
    old = {"type": "object", "properties": {"x": {"type": ["number", "null"]}}}
    new = {"type": "object", "properties": {"x": {"type": "number"}}}
    result = check_compatibility(old, new)
    assert result["compatible"] is False


def test_validator_handles_arrays_and_nested_objects() -> None:
    schema = {
        "type": "object",
        "required": ["rows"],
        "properties": {
            "rows": {"type": "array", "items": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}}
        },
    }
    assert validate_instance({"rows": [{"id": 1}, {"id": 2}]}, schema) == []
    assert validate_instance({"rows": [{"id": "x"}]}, schema)


class _Response:
    def __init__(self, status_code: int, payload: dict) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> dict:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


def test_registry_register_posts_json_schema(monkeypatch) -> None:
    captured = {}

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json, timeout=timeout)
        return _Response(200, {"id": 7})

    monkeypatch.setattr("src.streaming.schema_registry.httpx.post", fake_post)
    schema = load_local_schema("lab-results-value")
    schema_id = SchemaRegistryClient("http://registry:8081").register("lab-results-value", schema)
    assert schema_id == 7
    assert captured["url"].endswith("/subjects/lab-results-value/versions")
    assert captured["json"]["schemaType"] == "JSON"


def test_registry_ensure_registered_reuses_identical_schema(monkeypatch) -> None:
    schema = load_local_schema("lab-results-value")

    def fake_get(url, timeout):
        import json

        return _Response(200, {"id": 11, "schema": json.dumps(schema)})

    monkeypatch.setattr("src.streaming.schema_registry.httpx.get", fake_get)
    assert SchemaRegistryClient("http://registry:8081").ensure_registered("lab-results-value", schema) == 11


def test_registry_ensure_registered_creates_when_absent(monkeypatch) -> None:
    schema = load_local_schema("lab-results-value")
    monkeypatch.setattr(
        "src.streaming.schema_registry.httpx.get", lambda url, timeout: _Response(404, {})
    )
    monkeypatch.setattr(
        "src.streaming.schema_registry.httpx.post", lambda url, json, timeout: _Response(200, {"id": 12})
    )
    assert SchemaRegistryClient("http://registry:8081").ensure_registered("lab-results-value", schema) == 12
