"""Shared pytest fixtures (small in-memory frames, toy model bundle)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from src.data.preprocessing import MODEL_FEATURES, prepare_dataset
from src.models.evaluation import encode_target
from src.models.predict import ModelService, sha256_file

RAW_COLUMNS = [
    "Age", "Gender", "ESR", "CRP", "RF", "Anti-CCP", "HLA-B27", "ANA", "Anti-Ro",
    "Anti-La", "Anti-dsDNA", "Anti-Sm", "C3", "C4", "Disease",
]
RAW_CLASSES = [
    "Rheumatoid Arthritis",
    "Reactive Arthritis",
    "Ankylosing Spondylitis",
    "Sjögren's Syndrome",
    "Systemic Lupus Erythematosus",
    "Psoriatic Arthritis",
    "Normal",
]


@pytest.fixture
def raw_frame() -> pd.DataFrame:
    """A small, schema-complete raw frame with realistic missingness."""
    rng = np.random.RandomState(0)
    rows = []
    for class_idx, disease in enumerate(RAW_CLASSES):
        for k in range(10):
            rows.append(
                {
                    "Age": int(rng.randint(20, 80)),
                    "Gender": "Male" if (class_idx + k) % 2 else "Female",
                    "ESR": float(rng.randint(5, 50)),
                    "CRP": float(rng.uniform(0.5, 30)),
                    "RF": float(rng.uniform(0, 40)),
                    "Anti-CCP": float(rng.uniform(0, 40)),
                    "HLA-B27": "Positive" if class_idx == 2 else "Negative",
                    "ANA": "Positive" if class_idx in (3, 4) else "Negative",
                    "Anti-Ro": "Positive" if class_idx == 3 else "Negative",
                    "Anti-La": "Negative",
                    "Anti-dsDNA": "Positive" if class_idx == 4 else "Negative",
                    "Anti-Sm": "Negative",
                    "C3": float(rng.randint(50, 205)),
                    "C4": float(rng.randint(5, 74)),
                    "Disease": disease,
                }
            )
    df = pd.DataFrame(rows, columns=RAW_COLUMNS)
    df.loc[::7, "CRP"] = np.nan
    df.loc[::5, "ANA"] = np.nan
    df.loc[::9, "Anti-dsDNA"] = np.nan
    return df


@pytest.fixture
def prepared_frame(raw_frame: pd.DataFrame) -> pd.DataFrame:
    prepared, _ = prepare_dataset(raw_frame)
    return prepared


@pytest.fixture
def toy_model_service(prepared_frame: pd.DataFrame, tmp_path) -> ModelService:
    """A tiny fitted LightGBM bundle, enough to exercise inference + SHAP."""
    X = prepared_frame[MODEL_FEATURES]
    y = encode_target(prepared_frame["disease"])
    model = LGBMClassifier(
        n_estimators=8, num_leaves=5, min_child_samples=2, random_state=0, verbose=-1
    )
    model.fit(X, y)
    bundle = {
        "model": model,
        "feature_names": MODEL_FEATURES,
        "class_order": [
            "rheumatoid_arthritis",
            "ankylosing_spondylitis",
            "sjogren_syndrome",
            "psoriatic_arthritis",
            "systemic_lupus_erythematosus",
            "reactive_arthritis",
            "control",
        ],
        "thresholds": {c: 1.01 for c in [
            "rheumatoid_arthritis",
            "ankylosing_spondylitis",
            "sjogren_syndrome",
            "psoriatic_arthritis",
            "systemic_lupus_erythematosus",
            "reactive_arthritis",
            "control",
        ]},
        "temperature": 1.0,
        "metadata": {"version": "test-0.1", "metrics": {}, "library_versions": {}},
    }
    path = tmp_path / "toy_model.joblib"
    joblib.dump(bundle, path)
    path.with_suffix(".sha256").write_text(sha256_file(path), encoding="utf-8")
    return ModelService(path)


@pytest.fixture
def toy_patient() -> dict:
    return {
        "age": 45,
        "gender": "Female",
        "esr": 38.0,
        "crp": 21.5,
        "rf": 32.0,
        "anti_ccp": 30.0,
        "hla_b27": "Negative",
        "ana": "Positive",
        "anti_ro": "Positive",
        "anti_la": "Negative",
        "anti_dsdna": "Positive",
        "anti_sm": "Negative",
        "c3": 120.0,
        "c4": 40.0,
    }
