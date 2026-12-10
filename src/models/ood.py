"""Out-of-distribution guard for patient inputs.

The public dataset is truncated (for example CRP <= 30 while the API accepts
400).  A value outside the training support can still produce a confident
prediction, so the API flags it instead of silently extrapolating.

Build the reference file with::

    python -m src.models.ood
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src.data.preprocessing import BINARY_RAW
from src.utils.io import ARTIFACTS_DIR

RANGES_PATH = ARTIFACTS_DIR / "reference_ranges.json"
NUMERIC_FIELDS = ["age", "esr", "crp", "rf", "anti_ccp", "c3", "c4"]
BINARY_VALUES = ["Positive", "Negative"]
GENDER_VALUES = ["Male", "Female"]


def build_reference_ranges(
    frame: pd.DataFrame, source: str = "data/processed/train.csv"
) -> dict:
    """Summarise the training support for every numeric input."""
    numeric = {}
    for column in NUMERIC_FIELDS:
        values = pd.to_numeric(frame[column], errors="coerce").dropna()
        if values.empty:
            continue
        numeric[column] = {
            "min": float(values.min()),
            "p01": float(values.quantile(0.01)),
            "p99": float(values.quantile(0.99)),
            "max": float(values.max()),
            "mean": float(values.mean()),
            "std": float(values.std()),
            "n": int(values.size),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "n_rows": int(len(frame)),
        "numeric": numeric,
        "binary_allowed": BINARY_VALUES,
        "gender_allowed": GENDER_VALUES,
    }


def save_reference_ranges(reference: dict, path: Path = RANGES_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(reference, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_reference_ranges(path: Path = RANGES_PATH) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _issue(feature: str, value, low, high, severity: str, reason: str) -> dict:
    return {
        "feature": feature,
        "value": value,
        "low": low,
        "high": high,
        "severity": severity,
        "reason": reason,
    }


def check_patient(patient: dict, reference: dict) -> dict:
    """Compare one raw patient payload with the training support."""
    issues: list[dict] = []
    for feature, stats in reference.get("numeric", {}).items():
        value = patient.get(feature)
        if value is None or value == "":
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            issues.append(_issue(feature, str(value), stats["min"], stats["max"], "severe", "not numeric"))
            continue
        if numeric < stats["min"] or numeric > stats["max"]:
            issues.append(
                _issue(feature, numeric, stats["min"], stats["max"], "severe", "outside training min/max")
            )
        elif numeric < stats["p01"] or numeric > stats["p99"]:
            issues.append(
                _issue(feature, numeric, stats["p01"], stats["p99"], "warning", "outside training 1st-99th percentile")
            )

    for feature in BINARY_RAW:
        value = patient.get(feature)
        if value not in (None, "") and value not in reference.get("binary_allowed", BINARY_VALUES):
            issues.append(_issue(feature, str(value), None, None, "severe", "unexpected binary value"))
    gender = patient.get("gender")
    if gender not in (None, "") and gender not in reference.get("gender_allowed", GENDER_VALUES):
        issues.append(_issue("gender", str(gender), None, None, "severe", "unexpected gender value"))

    severe = [issue for issue in issues if issue["severity"] == "severe"]
    warnings = [issue for issue in issues if issue["severity"] == "warning"]
    if severe:
        warning = "Input outside the training range: " + ", ".join(i["feature"] for i in severe)
    elif warnings:
        warning = "Input near the training edge: " + ", ".join(i["feature"] for i in warnings)
    else:
        warning = None
    return {
        "out_of_distribution": bool(severe),
        "outside_reference_range": bool(issues),
        "ood_features": issues,
        "ood_warning": warning,
    }


def main() -> None:
    frame = pd.read_csv("data/processed/train.csv")
    reference = build_reference_ranges(frame)
    path = save_reference_ranges(reference)
    print(json.dumps({"path": str(path), "features": list(reference["numeric"])}, indent=2))


if __name__ == "__main__":
    main()
