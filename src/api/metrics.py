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
ABSTAIN_COUNT = Counter(
    "rheuma_abstain_predictions_total", "Predictions deferred for clinical review"
)
MODEL_LOADED = Gauge("rheuma_model_loaded", "1 when the model bundle is loaded")
TOP1_CONFIDENCE = Histogram(
    "rheuma_top1_confidence",
    "Top-1 probability of the served prediction",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0],
)
PREDICTION_SET_SIZE = Histogram(
    "rheuma_prediction_set_size",
    "Number of classes in the conformal prediction set",
    buckets=[1, 2, 3, 4, 5, 6, 7],
)
DRIFT_MAX_PSI = Gauge(
    "rheuma_drift_max_psi", "Maximum feature PSI from the latest drift job"
)
SHAP_LATENCY = Histogram(
    "rheuma_shap_seconds",
    "Time spent computing SHAP values per request",
    buckets=[0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0],
)


def observe_prediction(result: dict, latency_ms: float) -> None:
    """Update prediction-level metrics from a single response payload."""
    PREDICTION_COUNT.labels(predicted_class=result["predicted_class"]).inc()
    TOP1_CONFIDENCE.observe(float(result.get("probability") or 0.0))
    PREDICTION_SET_SIZE.observe(len(result.get("prediction_set") or []))
    if result.get("urgent"):
        URGENT_COUNT.inc()
    if result.get("abstain"):
        ABSTAIN_COUNT.inc()
