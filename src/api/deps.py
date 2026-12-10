"""Dependency wiring for the API (model service and feature store)."""
from __future__ import annotations

import os
from functools import lru_cache

import redis
from dotenv import load_dotenv
from fastapi import HTTPException

from src.data.load_raw import get_engine
from src.features.feature_store import FeatureStore
from src.models.ood import load_reference_ranges
from src.models.predict import ModelService
from src.utils.io import MODEL_PATH
from src.utils.secrets import secret


@lru_cache(maxsize=1)
def get_model_service() -> ModelService:
    """Load the model bundle once per process."""
    return ModelService(os.getenv("MODEL_PATH", str(MODEL_PATH)))


def require_model() -> ModelService:
    """FastAPI dependency: 503 when the model artefact is unavailable."""
    try:
        return get_model_service()
    except Exception as exc:  # noqa: BLE001 - surfaced as a clean 503
        raise HTTPException(status_code=503, detail=f"Model unavailable: {exc}") from exc


@lru_cache(maxsize=1)
def get_feature_store() -> FeatureStore | None:
    """Connect to Postgres + Redis; ``None`` when either is unreachable."""
    load_dotenv()
    try:
        engine = get_engine()
        client = redis.Redis.from_url(secret("REDIS_URL") or "redis://localhost:6379/0")
        client.ping()
        return FeatureStore(engine, client)
    except Exception:  # noqa: BLE001 - feature lookup is an optional endpoint
        return None


def require_feature_store() -> FeatureStore:
    """FastAPI dependency: 503 when the feature store is unavailable."""
    store = get_feature_store()
    if store is None:
        raise HTTPException(status_code=503, detail="Feature store (Postgres/Redis) is unavailable")
    return store


@lru_cache(maxsize=1)
def get_reference_ranges() -> dict | None:
    """Training-support ranges for the OOD guard (``None`` if not built)."""
    try:
        return load_reference_ranges()
    except FileNotFoundError:
        return None
