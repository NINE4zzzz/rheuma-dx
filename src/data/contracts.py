"""Declarative data contracts for the ETL layers.

Each contract checks column presence, dtypes, value ranges, null rates and
uniqueness.  ``assert_contract`` fails the pipeline early instead of letting a
bad batch reach the feature store or the model.
"""
from __future__ import annotations

import pandas as pd

from src.data.preprocessing import CLASS_ORDER, MODEL_FEATURES


def _numeric(name: str, minimum: float | None = None, maximum: float | None = None) -> dict:
    return {"kind": "numeric", "min": minimum, "max": maximum}


def _categorical(name: str, allowed: set | None = None) -> dict:
    return {"kind": "categorical", "allowed": allowed}


RAW_NUMERIC = {
    "age": _numeric("age", 18, 100),
    "esr": _numeric("esr", 0, 150),
    "crp": _numeric("crp", 0, 400),
    "rf": _numeric("rf", 0, 1000),
    "anti_ccp": _numeric("anti_ccp", 0, 1000),
    "c3": _numeric("c3", 10, 300),
    "c4": _numeric("c4", 1, 100),
}
BINARY = {"hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"}

CONTRACTS: dict[str, dict] = {
    "raw": {
        "required": ["age", "gender", "disease", *RAW_NUMERIC, *BINARY],
        "numeric": RAW_NUMERIC,
        "binary_text": BINARY,
        "categorical": {"gender": {"Male", "Female"}},
        "key": None,
        "max_null_rate": {"age": 0.0, "gender": 0.0, "anti_sm": 0.6},
    },
    "cleaned": {
        "required": ["patient_id", "age", "gender", "disease", *RAW_NUMERIC, *BINARY],
        "numeric": RAW_NUMERIC,
        "binary": BINARY,
        "categorical": {"gender": {"Male", "Female"}, "disease": set(CLASS_ORDER)},
        "key": "patient_id",
        "max_null_rate": {"age": 0.0, "gender": 0.0, "anti_sm": 0.6},
    },
    "features": {
        "required": ["patient_id", "disease", "split", *MODEL_FEATURES],
        "numeric": {name: _numeric(name) for name in MODEL_FEATURES},
        "categorical": {"split": {"train", "val", "test"}, "disease": set(CLASS_ORDER)},
        "key": "patient_id",
        "max_null_rate": {"age": 0.0, "anti_sm": 0.6},
    },
    "enriched": {
        "required": ["antibody", "associated_disease", "source"],
        "key": None,
    },
}


def validate_contract(df: pd.DataFrame, name: str) -> dict:
    """Return a PASS/FAIL report for one layer."""
    contract = CONTRACTS[name]
    checks: list[dict] = []

    def add(check: str, ok: bool, detail: str) -> None:
        checks.append({"check": check, "status": "PASS" if ok else "FAIL", "detail": detail})

    missing = [column for column in contract.get("required", []) if column not in df.columns]
    add("required_columns", not missing, f"missing={missing}" if missing else "all present")

    for column, spec in contract.get("numeric", {}).items():
        if column not in df.columns:
            continue
        series = pd.to_numeric(df[column], errors="coerce")
        bad = int(series.isna().sum() - df[column].isna().sum())
        add(f"numeric:{column}", bad == 0, f"non_numeric={bad}")
        valid = series.dropna()
        if spec.get("min") is not None:
            below = int((valid < spec["min"]).sum())
            add(f"min:{column}", below == 0, f"below {spec['min']}: {below}")
        if spec.get("max") is not None:
            above = int((valid > spec["max"]).sum())
            add(f"max:{column}", above == 0, f"above {spec['max']}: {above}")

    for column in contract.get("binary", set()):
        if column not in df.columns:
            continue
        values = set(pd.to_numeric(df[column], errors="coerce").dropna().unique())
        add(f"binary:{column}", values <= {0.0, 1.0}, f"values={sorted(values)}")

    for column in contract.get("binary_text", set()):
        if column not in df.columns:
            continue
        values = set(df[column].dropna().astype(str).unique())
        add(
            f"binary_text:{column}",
            values <= {"Positive", "Negative"},
            f"values={sorted(values)}",
        )

    for column, allowed in contract.get("categorical", {}).items():
        if column not in df.columns:
            continue
        values = set(df[column].dropna().astype(str).unique())
        add(f"allowed:{column}", values <= allowed, f"unexpected={sorted(values - allowed)}")

    for column, limit in contract.get("max_null_rate", {}).items():
        if column not in df.columns:
            continue
        rate = float(df[column].isna().mean())
        add(f"null_rate:{column}", rate <= limit, f"{rate:.3f} <= {limit}")

    key = contract.get("key")
    if key and key in df.columns:
        duplicates = int(df[key].duplicated().sum())
        add(f"unique:{key}", duplicates == 0, f"duplicates={duplicates}")

    failed = [check for check in checks if check["status"] == "FAIL"]
    return {
        "contract": name,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed": [check["check"] for check in failed],
    }


def assert_contract(df: pd.DataFrame, name: str) -> dict:
    report = validate_contract(df, name)
    if report["status"] != "PASS":
        raise ValueError(f"Data contract {name} failed: {report['failed']}")
    return report
