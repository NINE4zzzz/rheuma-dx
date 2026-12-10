"""FastAPI application exposing the rheuma-dx prediction service."""
from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
import redis
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import text

from src.api import deps, metrics, reporting, security
from src.api.schemas import (
    BatchInput,
    FeaturesResponse,
    HealthResponse,
    ModelInfoResponse,
    PatientInput,
    PredictionResponse,
)
from src.data.load_raw import get_engine
from src.features.feature_store import FeatureStore
from src.models.ood import check_patient
from src.models.predict import ModelService, raw_patient_to_frame
from src.utils.logging import get_logger
from src.utils.secrets import secret

logger = get_logger(__name__)

DESCRIPTION = (
    "Differential diagnosis of rheumatic and autoimmune diseases from a laboratory panel. "
    "Returns the top-3 ranked diagnoses, SHAP explanations and an urgency flag."
)
STATIC_DIR = Path(__file__).parent / "static"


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


app = FastAPI(title="rheuma-dx API", version="1.2.0", description=DESCRIPTION, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


_RATE_LIMITER = security.RateLimiter()
_AUDIT_LOGGER = security.AuditLogger()


def _is_protected(path: str) -> bool:
    return (
        path.startswith("/predict")
        or path.startswith("/features")
        or path.startswith("/model")
        or path.startswith("/report")
    )


def _client_key(request: Request) -> str:
    return request.client.host if request.client else "unknown"


def _rate_limit_check(request: Request) -> tuple[bool, int]:
    return _RATE_LIMITER.allow(_client_key(request))


def _reset_rate_limiter() -> None:
    _RATE_LIMITER.reset()


@app.middleware("http")
async def security_guard(request: Request, call_next):
    """Optional API key, rate limit and request-size guard."""
    max_bytes = int(os.getenv("MAX_REQUEST_BYTES", "1000000") or 0)
    length = request.headers.get("content-length")
    if max_bytes and length:
        try:
            too_large = int(length) > max_bytes
        except ValueError:
            too_large = False
        if too_large:
            return JSONResponse(status_code=413, content={"detail": "Request body too large"})
    if _is_protected(request.url.path):
        expected = secret("API_KEY")
        if expected and request.headers.get("X-API-Key") != expected:
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API key"},
                headers={"WWW-Authenticate": "ApiKey"},
            )
        allowed, retry_after = _rate_limit_check(request)
        if not allowed:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded"},
                headers={"Retry-After": str(retry_after)},
            )
    return await call_next(request)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request id, measure latency and update Prometheus counters."""
    request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = time.perf_counter() - start
    response.headers["X-Request-ID"] = request_id
    security.apply_security_headers(response, request.url.scheme)
    route = request.scope.get("route")
    endpoint = getattr(route, "path", request.url.path)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-cache, must-revalidate"
    if _is_protected(request.url.path) or response.status_code in (401, 413, 429):
        _AUDIT_LOGGER.log(
            request_id=request_id,
            method=request.method,
            path=request.url.path,
            status=response.status_code,
            client=_client_key(request),
            api_key=request.headers.get("X-API-Key"),
            latency_ms=elapsed * 1000,
        )
    metrics.REQUEST_COUNT.labels(
        method=request.method, endpoint=endpoint, status=str(response.status_code)
    ).inc()
    metrics.REQUEST_LATENCY.labels(endpoint=endpoint).observe(elapsed)
    return response


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Never leak stack traces to clients; the request id links to server logs."""
    request_id = getattr(request.state, "request_id", None)
    logger.exception(
        "Unhandled exception request_id=%s path=%s", request_id, request.url.path
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": request_id},
    )


@app.get("/", include_in_schema=False)
def root() -> FileResponse:
    """Serve the clinician-facing web interface."""
    return FileResponse(STATIC_DIR / "index.html")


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


@app.get("/ready", include_in_schema=False)
def ready() -> JSONResponse:
    """Readiness probe: model plus configured Postgres/Redis dependencies."""
    checks: dict = {"model": False, "database": None, "redis": None}
    try:
        deps.get_model_service()
        checks["model"] = True
    except Exception as exc:  # noqa: BLE001
        checks["model_error"] = str(exc)[:200]

    if secret("DATABASE_URL"):
        try:
            engine = get_engine()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            checks["database"] = True
        except Exception as exc:  # noqa: BLE001
            checks["database"] = False
            checks["database_error"] = str(exc)[:200]

    redis_url = secret("REDIS_URL")
    if redis_url:
        try:
            redis.Redis.from_url(
                redis_url, socket_connect_timeout=1, socket_timeout=1
            ).ping()
            checks["redis"] = True
        except Exception as exc:  # noqa: BLE001
            checks["redis"] = False
            checks["redis_error"] = str(exc)[:200]

    ok = checks["model"] and checks["database"] is not False and checks["redis"] is not False
    return JSONResponse(
        status_code=200 if ok else 503,
        content={"status": "ready" if ok else "not_ready", "checks": checks},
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
    patient = payload.model_dump()
    try:
        result = service.predict_patient(patient, explain=True)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
    reference = deps.get_reference_ranges()
    if reference is not None:
        result.update(check_patient(patient, reference))
    latency_ms = (time.perf_counter() - start) * 1000.0
    metrics.observe_prediction(result, latency_ms)
    return {**result, "latency_ms": round(latency_ms, 2), "request_id": request.state.request_id}


@app.post("/report", include_in_schema=True)
def report(
    payload: PatientInput,
    request: Request,
    lang: str = "en",
    service: ModelService = Depends(deps.require_model),
) -> Response:
    """One-page PDF report for a patient (server-side generation)."""
    patient = payload.model_dump()
    result = service.predict_patient(patient, explain=True)
    reference = deps.get_reference_ranges()
    if reference is not None:
        result.update(check_patient(patient, reference))
    pdf = reporting.build_prediction_report(patient, result, request.state.request_id, lang)
    return Response(
        content=pdf,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="rheuma-report-{request.state.request_id[:8]}.pdf"'
        },
    )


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
    reference = deps.get_reference_ranges()
    latency_ms = (time.perf_counter() - start) * 1000.0
    per_item = round(latency_ms / max(len(results), 1), 2)
    for patient, result in zip(payload.patients, results):
        if reference is not None:
            result.update(check_patient(patient.model_dump(), reference))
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
