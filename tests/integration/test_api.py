"""API integration tests through FastAPI's TestClient (no external services)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from src.api import deps
from src.api.main import app


class FakeStore:
    """Online/offline double for the feature-store dependency."""

    def get_online(self, patient_id: str):
        return {"age": 45, "rf": 32.0} if patient_id == "P000001" else None

    def get_offline(self, patient_id: str, as_of: str | None = None):
        return {"age": 40, "as_of": as_of} if patient_id == "P000002" else None


@pytest.fixture
def client(toy_model_service, monkeypatch):
    monkeypatch.setattr(deps, "get_model_service", lambda: toy_model_service)
    app.dependency_overrides[deps.require_model] = lambda: toy_model_service
    app.dependency_overrides[deps.require_feature_store] = lambda: FakeStore()
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def test_health(client) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_version"] == "test-0.1"


def test_predict_endpoint(client, toy_patient) -> None:
    response = client.post("/predict", json=toy_patient)
    assert response.status_code == 200
    body = response.json()
    assert len(body["top3"]) == 3
    assert body["latency_ms"] >= 0
    assert body["request_id"]
    assert response.headers["X-Request-ID"] == body["request_id"]
    assert body["shap_top_features"]


def test_predict_returns_request_id_header(client, toy_patient) -> None:
    response = client.post("/predict", json=toy_patient, headers={"X-Request-ID": "req-123"})
    assert response.headers["X-Request-ID"] == "req-123"
    assert response.json()["request_id"] == "req-123"


def test_predict_validation_error(client, toy_patient) -> None:
    response = client.post("/predict", json={**toy_patient, "age": 5})
    assert response.status_code == 422


def test_predict_batch(client, toy_patient) -> None:
    response = client.post("/predict/batch", json={"patients": [toy_patient, toy_patient]})
    assert response.status_code == 200
    assert len(response.json()) == 2


def test_predict_batch_limit(client, toy_patient) -> None:
    response = client.post("/predict/batch", json={"patients": [toy_patient] * 101})
    assert response.status_code == 422


def test_model_info(client) -> None:
    response = client.get("/model/info")
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "test-0.1"
    assert len(body["class_order"]) == 7
    assert body["feature_names"]


def test_features_online(client) -> None:
    response = client.get("/features/P000001")
    assert response.status_code == 200
    assert response.json()["source"] == "online"


def test_features_offline_fallback(client) -> None:
    response = client.get("/features/P000002?as_of=2024-12-30T00:00:00Z")
    assert response.status_code == 200
    body = response.json()
    assert body["source"] == "offline"
    assert body["features"]["as_of"] == "2024-12-30T00:00:00Z"


def test_features_not_found(client) -> None:
    assert client.get("/features/UNKNOWN").status_code == 404


def test_metrics_endpoint(client) -> None:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["content-type"]
    assert "rheuma_api_requests_total" in response.text


def test_model_unavailable_returns_503(toy_model_service) -> None:
    from fastapi import HTTPException

    def broken():
        raise HTTPException(status_code=503, detail="Model unavailable")

    app.dependency_overrides[deps.require_model] = broken
    try:
        with TestClient(app) as test_client:
            response = test_client.post("/predict", json={"age": 40, "gender": "Male"})
        assert response.status_code == 503
    finally:
        app.dependency_overrides.clear()
