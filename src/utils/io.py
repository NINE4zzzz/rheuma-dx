"""Filesystem and JSON helpers shared by all entry points."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
SAMPLES_DIR = DATA_DIR / "samples"
REFERENCE_DIR = DATA_DIR / "reference"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SHAP_DIR = ARTIFACTS_DIR / "shap"
FIGURES_DIR = ARTIFACTS_DIR / "figures"
COVERAGE_DIR = ARTIFACTS_DIR / "coverage"
DOCS_DIR = PROJECT_ROOT / "docs"

RAW_EXCEL = RAW_DIR / "Rheumatic and Autoimmune Disease Dataset.xlsx"
MODEL_PATH = ARTIFACTS_DIR / "model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"


def ensure_dirs() -> None:
    """Create the writable output directories if they do not exist."""
    for path in (PROCESSED_DIR, ARTIFACTS_DIR, SHAP_DIR, FIGURES_DIR, COVERAGE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def save_json(payload: Any, path: str | Path) -> None:
    """Write ``payload`` as UTF-8 JSON with stable formatting."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, ensure_ascii=False, default=_json_default)


def load_json(path: str | Path) -> Any:
    """Read a JSON document from ``path``."""
    with Path(path).open("r", encoding="utf-8") as fh:
        return json.load(fh)


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Persist a dataframe as UTF-8 CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def load_csv(path: str | Path) -> pd.DataFrame:
    """Load a UTF-8 CSV regardless of the platform default encoding."""
    return pd.read_csv(path, encoding="utf-8")


def _json_default(obj: Any) -> Any:
    """Fallback serialiser for NumPy scalars and arrays."""
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serialisable")
