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


def test_web_interface(client) -> None:
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "patientForm" in response.text
    css = client.get("/static/css/app.css")
    assert css.status_code == 200
    assert "text/css" in css.headers["content-type"]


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


def test_ready_endpoint(client, monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("REDIS_URL", raising=False)
    response = client.get("/ready")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ready"
    assert body["checks"]["model"] is True


def test_api_key_is_enforced_when_configured(client, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY", "secret")
    assert client.get("/model/info").status_code == 401
    assert client.get("/model/info", headers={"X-API-Key": "secret"}).status_code == 200
    # Health and documentation stay open for probes.
    assert client.get("/health").status_code == 200
    assert client.get("/docs").status_code == 200


def test_rate_limit_returns_429(client, monkeypatch) -> None:
    from src.api.main import _reset_rate_limiter

    monkeypatch.delenv("REDIS_URL", raising=False)
    _reset_rate_limiter()
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "1")
    try:
        first = client.get("/model/info")
        second = client.get("/model/info")
        assert first.status_code == 200
        assert second.status_code == 429
        assert second.headers.get("Retry-After")
    finally:
        _reset_rate_limiter()


def test_security_headers_are_present(client) -> None:
    response = client.get("/health")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "default-src 'self'" in response.headers["Content-Security-Policy"]


def test_request_size_limit(client, toy_patient, monkeypatch) -> None:
    monkeypatch.setenv("MAX_REQUEST_BYTES", "10")
    response = client.post("/predict", json=toy_patient)
    assert response.status_code == 413


def test_audit_log_is_written_without_raw_key(client, toy_patient, monkeypatch, tmp_path) -> None:
    import json

    audit_path = tmp_path / "audit.jsonl"
    monkeypatch.setenv("AUDIT_LOG_PATH", str(audit_path))
    monkeypatch.setenv("API_KEY", "secret")
    response = client.post("/predict", json=toy_patient, headers={"X-API-Key": "secret"})
    assert response.status_code == 200
    entries = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines()]
    assert entries[-1]["path"] == "/predict"
    assert entries[-1]["api_key_fingerprint"]
    assert "secret" not in audit_path.read_text(encoding="utf-8")


def test_predict_flags_out_of_distribution_values(client, toy_patient) -> None:
    normal = client.post("/predict", json=toy_patient)
    assert normal.status_code == 200
    assert normal.json()["outside_reference_range"] is False

    extreme = client.post("/predict", json={**toy_patient, "crp": 399.0})
    assert extreme.status_code == 200
    body = extreme.json()
    assert body["out_of_distribution"] is True
    assert "crp" in [issue["feature"] for issue in body["ood_features"]]
    assert body["ood_warning"]


def test_report_endpoint_returns_pdf(client, toy_patient) -> None:
    response = client.post("/report?lang=ru", json=toy_patient)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/pdf")
    assert response.content.startswith(b"%PDF")
