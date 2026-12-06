"""Prometheus metrics for the prediction API."""
from __future__ import annotations

from prometheus_client import Counter, Gauge, Histogram

REQUEST_COUNT = Counter(
    "rheuma_api_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "rheuma_api_request_latency_seconds",
    "HTTP request latency",
    ["endpoint"],
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.5],
)
PREDICTION_COUNT = Counter(
    "rheuma_predictions_total", "Predictions served", ["predicted_class"]
)
URGENT_COUNT = Counter("rheuma_urgent_predictions_total", "Predictions flagged as urgent")
MODEL_LOADED = Gauge("rheuma_model_loaded", "1 when the model bundle is loaded")
SHAP_LATENCY = Histogram(
    "rheuma_shap_seconds",
    "Time spent computing SHAP values per request",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)


def observe_prediction(result: dict, latency_ms: float) -> None:
    """Update prediction-level metrics from a single response payload."""
    PREDICTION_COUNT.labels(predicted_class=result["predicted_class"]).inc()
    if result.get("urgent"):
        URGENT_COUNT.inc()
