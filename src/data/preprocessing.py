"""Cleaning, feature engineering and stratified splitting.

The public dataset (Data in Brief, PMC12152559) stores the target as
``Disease`` with human-readable labels (``Normal`` for the control group) and
binary laboratory results as ``Positive`` / ``Negative`` strings.  This module
normalises everything into a single canonical representation that is shared by
the SQL layers, the notebooks and the ML code.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.io import PROCESSED_DIR, RAW_EXCEL, load_json, save_json
from src.utils.logging import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Canonical schema
# ---------------------------------------------------------------------------
RAW_TO_CANONICAL = {
    "Age": "age",
    "Gender": "gender",
    "ESR": "esr",
    "CRP": "crp",
    "RF": "rf",
    "Anti-CCP": "anti_ccp",
    "HLA-B27": "hla_b27",
    "ANA": "ana",
    "Anti-Ro": "anti_ro",
    "Anti-La": "anti_la",
    "Anti-dsDNA": "anti_dsdna",
    "Anti-Sm": "anti_sm",
    "C3": "c3",
    "C4": "c4",
    "Disease": "disease",
}

LABEL_MAP = {
    "Rheumatoid Arthritis": "rheumatoid_arthritis",
    "Reactive Arthritis": "reactive_arthritis",
    "Ankylosing Spondylitis": "ankylosing_spondylitis",
    "Sjögren's Syndrome": "sjogren_syndrome",
    "Systemic Lupus Erythematosus": "systemic_lupus_erythematosus",
    "Psoriatic Arthritis": "psoriatic_arthritis",
    "Normal": "control",
    "Control": "control",
}

CLASS_ORDER = [
    "rheumatoid_arthritis",
    "ankylosing_spondylitis",
    "sjogren_syndrome",
    "psoriatic_arthritis",
    "systemic_lupus_erythematosus",
    "reactive_arthritis",
    "control",
]

CLASS_DISPLAY = {
    "rheumatoid_arthritis": "Rheumatoid Arthritis",
    "ankylosing_spondylitis": "Ankylosing Spondylitis",
    "sjogren_syndrome": "Sjögren Syndrome",
    "psoriatic_arthritis": "Psoriatic Arthritis",
    "systemic_lupus_erythematosus": "Systemic Lupus Erythematosus",
    "reactive_arthritis": "Reactive Arthritis",
    "control": "Control",
}

BINARY_RAW = ["hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"]
NUMERIC_RAW = ["age", "esr", "crp", "rf", "anti_ccp", "c3", "c4"]

# Plausibility bounds used for QC only (values outside are set to missing and
# counted in the QC report -- they are never silently clipped).
VALID_RANGES = {
    "age": (0, 120),
    "esr": (0, 200),
    "crp": (0, 500),
    "rf": (0, 2000),
    "anti_ccp": (0, 2000),
    "c3": (1, 400),
    "c4": (0.1, 200),
}

# ---------------------------------------------------------------------------
# Model feature groups
# ---------------------------------------------------------------------------
BASE_PANEL = [
    "age",
    "gender_male",
    "esr",
    "crp",
    "rf",
    "c3",
    "c4",
    "crp_esr_ratio",
    "inflammation_index",
    "rf_ccp_ratio",
    "complement_ratio",
    "n_missing",
    "age_group",
]
AUTOANTIBODY_PANEL = [
    "anti_ccp",
    "hla_b27",
    "ana",
    "anti_ro",
    "anti_la",
    "anti_dsdna",
    "anti_sm",
    "autoantibody_burden",
]
NUMERIC_FEATURES = [
    "age",
    "esr",
    "crp",
    "rf",
    "anti_ccp",
    "c3",
    "c4",
    "crp_esr_ratio",
    "inflammation_index",
    "rf_ccp_ratio",
    "complement_ratio",
    "autoantibody_burden",
    "n_missing",
]
BINARY_FEATURES = ["gender_male", "hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"]
MODEL_FEATURES = NUMERIC_FEATURES + BINARY_FEATURES + ["age_group"]

# Pairwise interactions motivated by the confusion analysis (AS vs RA/PsA,
# SLE serology, RF/anti-CCP).  They are always computed; the bundle decides
# which subset the model consumes.
INTERACTION_FEATURES = [
    "hla_b27_x_crp",
    "hla_b27_x_esr",
    "rf_x_ccp",
    "ana_x_dsdna",
    "c3_x_c4",
    "crp_x_esr",
]
EXTENDED_FEATURES = MODEL_FEATURES + INTERACTION_FEATURES


# ---------------------------------------------------------------------------
# Loading / cleaning
# ---------------------------------------------------------------------------
def load_raw_excel(path: str | Path = RAW_EXCEL, sheet_name: str = "Sheet1") -> pd.DataFrame:
    """Read the source workbook without any transformation."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Raw dataset not found at {path}. Place the provided .xlsx file in data/raw/."
        )
    return pd.read_excel(path, sheet_name=sheet_name)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the published columns to the canonical snake_case schema.

    The function is idempotent: already-normalised frames pass through, which
    lets the ETL reuse the same preparation code on ``raw.patients``.
    """
    raw_cols = list(RAW_TO_CANONICAL)
    canonical_cols = list(RAW_TO_CANONICAL.values())
    if all(c in df.columns for c in raw_cols):
        out = df.rename(columns=RAW_TO_CANONICAL).copy()
    elif all(c in df.columns for c in canonical_cols):
        out = df.copy()
    else:
        missing_raw = [c for c in raw_cols if c not in df.columns]
        missing_canonical = [c for c in canonical_cols if c not in df.columns]
        raise ValueError(
            "Expected either the published columns or the canonical schema. "
            f"Missing published: {missing_raw}; missing canonical: {missing_canonical}"
        )
    return out[canonical_cols]


def _clean_strings(series: pd.Series) -> pd.Series:
    return series.astype("string").str.strip()


def clean_dataset(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Canonicalise dtypes, encode binaries, map labels and run QC checks.

    Returns the cleaned frame plus a QC report dictionary.
    """
    out = normalize_columns(df)
    qc: dict = {"input_rows": int(len(out))}

    out["gender"] = _clean_strings(out["gender"])
    bad_gender = ~out["gender"].isin(["Male", "Female"])
    qc["invalid_gender"] = int(bad_gender.sum())
    out.loc[bad_gender, "gender"] = pd.NA
    out["gender_male"] = out["gender"].map({"Male": 1.0, "Female": 0.0}).astype(float)

    for col in BINARY_RAW:
        out[col] = _clean_strings(out[col])
        bad = ~out[col].isin(["Positive", "Negative"]) & out[col].notna()
        qc[f"invalid_{col}"] = int(bad.sum())
        out.loc[bad, col] = pd.NA
        out[col] = out[col].map({"Positive": 1.0, "Negative": 0.0}).astype(float)

    for col in NUMERIC_RAW:
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)
        lo, hi = VALID_RANGES[col]
        bad = out[col].notna() & ((out[col] < lo) | (out[col] > hi))
        qc[f"out_of_range_{col}"] = int(bad.sum())
        out.loc[bad, col] = np.nan

    out["age_group"] = pd.cut(
        out["age"], bins=[-1, 39, 64, 200], labels=[0, 1, 2]
    ).astype(float)

    out["disease_raw"] = _clean_strings(out["disease"])
    unmapped = ~out["disease_raw"].isin(LABEL_MAP)
    if unmapped.any():
        raise ValueError(f"Unknown target labels: {out.loc[unmapped, 'disease_raw'].unique()}")
    out["disease"] = out["disease_raw"].map(LABEL_MAP)

    qc["duplicates_removed"] = int(out.duplicated().sum())
    out = out.drop_duplicates().reset_index(drop=True)
    out.insert(0, "patient_id", [f"P{i:06d}" for i in range(1, len(out) + 1)])
    out = out.drop(columns=["disease_raw"])

    qc["rows_after"] = int(len(out))
    qc["class_counts"] = {k: int(v) for k, v in out["disease"].value_counts().items()}
    qc["missing_rate"] = {c: round(float(out[c].isna().mean()), 4) for c in out.columns}
    logger.info(
        "Cleaned dataset: %d rows, %d classes, %d duplicates removed",
        len(out),
        out["disease"].nunique(),
        qc["duplicates_removed"],
    )
    return out, qc


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add clinically motivated derived features (NaN-aware)."""
    out = df.copy()
    esr = out["esr"].replace(0, np.nan)
    c4 = out["c4"].replace(0, np.nan)
    out["crp_esr_ratio"] = out["crp"] / esr
    out["inflammation_index"] = np.log1p(out["crp"].clip(lower=0)) + np.log1p(out["esr"].clip(lower=0))
    out["rf_ccp_ratio"] = out["rf"] / (out["anti_ccp"] + 1.0)
    out["complement_ratio"] = out["c3"] / c4
    out["autoantibody_burden"] = out[BINARY_RAW].sum(axis=1, skipna=True)
    out["n_missing"] = out[NUMERIC_RAW + BINARY_RAW].isna().sum(axis=1)
    return out


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add the pairwise interaction block (NaN-aware, purely multiplicative)."""
    out = df.copy()
    out["hla_b27_x_crp"] = out["hla_b27"] * out["crp"]
    out["hla_b27_x_esr"] = out["hla_b27"] * out["esr"]
    out["rf_x_ccp"] = out["rf"] * out["anti_ccp"]
    out["ana_x_dsdna"] = out["ana"] * out["anti_dsdna"]
    out["c3_x_c4"] = out["c3"] * out["c4"]
    out["crp_x_esr"] = out["crp"] * out["esr"]
    return out


def prepare_dataset(raw: pd.DataFrame | None = None) -> tuple[pd.DataFrame, dict]:
    """Full deterministic preparation: clean + derived features."""
    if raw is None:
        raw = load_raw_excel()
    cleaned, qc = clean_dataset(raw)
    prepared = add_derived_features(cleaned)
    return prepared, qc


# ---------------------------------------------------------------------------
# Splits
# ---------------------------------------------------------------------------
def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.15,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation/test split on the 7-class target."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["disease"], random_state=seed
    )
    rel_val = val_size / (1.0 - test_size)
    train, val = train_test_split(
        train_val, test_size=rel_val, stratify=train_val["disease"], random_state=seed
    )
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


def save_splits(
    train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, out_dir: str | Path = PROCESSED_DIR
) -> None:
    """Persist splits as UTF-8 CSVs plus a metadata file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, frame in (("train", train), ("val", val), ("test", test)):
        frame.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")
    metadata = {
        "seed": 42,
        "sizes": {"train": len(train), "val": len(val), "test": len(test)},
        "class_counts": {
            "train": train["disease"].value_counts().to_dict(),
            "val": val["disease"].value_counts().to_dict(),
            "test": test["disease"].value_counts().to_dict(),
        },
    }
    save_json(metadata, out_dir / "split_metadata.json")


def load_splits(out_dir: str | Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load previously saved splits."""
    out_dir = Path(out_dir)
    return (
        pd.read_csv(out_dir / "train.csv", encoding="utf-8"),
        pd.read_csv(out_dir / "val.csv", encoding="utf-8"),
        pd.read_csv(out_dir / "test.csv", encoding="utf-8"),
    )


def load_split_metadata(out_dir: str | Path = PROCESSED_DIR) -> dict:
    """Load split metadata written by :func:`save_splits`."""
    return load_json(Path(out_dir) / "split_metadata.json")


def get_feature_target(df: pd.DataFrame, features: list[str] | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Return ``X`` (selected feature columns) and ``y`` (canonical class id)."""
    features = features or MODEL_FEATURES
    return df[features].copy(), df["disease"].copy()
