"""FastAPI application exposing the rheuma-dx prediction service."""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from src.api import deps, metrics
from src.api.schemas import (
    BatchInput,
    FeaturesResponse,
    HealthResponse,
    ModelInfoResponse,
    PatientInput,
    PredictionResponse,
)
from src.features.feature_store import FeatureStore
from src.models.predict import ModelService, raw_patient_to_frame

DESCRIPTION = (
    "Differential diagnosis of rheumatic and autoimmune diseases from a laboratory panel. "
    "Returns the top-3 ranked diagnoses, SHAP explanations and an urgency flag."
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Warm the model at startup; the service stays up in a degraded state on failure."""
    try:
        service = deps.get_model_service()
        warm_frame = pd.DataFrame([{name: 0.0 for name in service.feature_names}])
        service.predict_frame(warm_frame, explain=True)  # builds the SHAP explainer
        metrics.MODEL_LOADED.set(1)
        app.state.model_version = service.metadata.get("version")
    except Exception as exc:  # noqa: BLE001
        metrics.MODEL_LOADED.set(0)
        app.state.model_error = str(exc)
    yield


app = FastAPI(title="rheuma-dx API", version="1.0.0", description=DESCRIPTION, lifespan=lifespan)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id, measure latency and update Prometheus counters."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = request_id
    route = request.scope.get("route")
    endpoint = getattr(route, "path", request.url.path)
    metrics.REQUEST_COUNT.labels(
        method=request.method, endpoint=endpoint, status=str(response.status_code)
    ).inc()
    metrics.REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces to clients; the request id links to server logs."""
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": getattr(request.state, "request_id", None),
        },
    )


@app.get("/", include_in_schema=False)
def root() -> dict:
    return {"service": "rheuma-dx", "docs": "/docs", "health": "/health"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Liveness/readiness probe: reports whether the model bundle is loaded."""
    try:
        service = deps.get_model_service()
    except Exception as exc:  # noqa: BLE001
        return HealthResponse(status="degraded", model_loaded=False, detail=str(exc))
    return HealthResponse(
        status="ok", model_loaded=True, model_version=service.metadata.get("version")
    )


@app.get("/model/info", response_model=ModelInfoResponse)
def model_info(service: ModelService = Depends(deps.require_model)) -> ModelInfoResponse:
    """Model card summary for the deployed artefact."""
    meta = service.metadata
    return ModelInfoResponse(
        model_version=str(meta.get("version", "unknown")),
        trained_at=meta.get("trained_at"),
        class_order=service.class_order,
        feature_names=service.feature_names,
        thresholds=service.thresholds,
        metrics=meta.get("metrics", {}),
        library_versions=meta.get("library_versions", {}),
        dataset_sha256=meta.get("dataset_sha256"),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(
    payload: PatientInput,
    request: Request,
    service: ModelService = Depends(deps.require_model),
) -> dict:
    """Ranked differential diagnosis for a single patient."""
    start = time.perf_counter()
    try:
        result = service.predict_patient(payload.model_dump(), explain=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics.observe_prediction(result, latency_ms)
    return {**result, "latency_ms": round(latency_ms, 2), "request_id": request.state.request_id}


@app.post("/predict/batch", response_model=list[PredictionResponse])
def predict_batch(
    payload: BatchInput,
    request: Request,
    service: ModelService = Depends(deps.require_model),
) -> list[dict]:
    """Batch prediction (1..100 patients) with a single vectorised inference."""
    start = time.perf_counter()
    frame = pd.concat(
        [raw_patient_to_frame(p.model_dump()) for p in payload.patients], ignore_index=True
    )
    results = service.predict_frame(frame, explain=True)
    latency_ms = (time.perf_counter() - start) * 1000.0
    per_item = round(latency_ms / max(len(results), 1), 2)
    for result in results:
        metrics.observe_prediction(result, per_item)
        result["latency_ms"] = per_item
        result["request_id"] = request.state.request_id
    return results


@app.get("/features/{patient_id}", response_model=FeaturesResponse)
def get_features(
    patient_id: str,
    as_of: str | None = None,
    store: FeatureStore = Depends(deps.require_feature_store),
) -> FeaturesResponse:
    """Online feature lookup with an offline point-in-time fallback."""
    online = store.get_online(patient_id)
    if online is not None:
        return FeaturesResponse(patient_id=patient_id, source="online", features=online)
    offline = store.get_offline(patient_id, as_of=as_of)
    if offline is None:
        raise HTTPException(status_code=404, detail=f"No features for patient {patient_id}")
    return FeaturesResponse(patient_id=patient_id, source="offline", features=offline)


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics() -> Response:
    """Prometheus scrape endpoint."""
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)
