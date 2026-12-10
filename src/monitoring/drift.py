"""Data-drift monitoring: PSI and Kolmogorov-Smirnov per feature.

Usage::

    python -m src.monitoring.drift --reference data/processed/train.csv \
        --current data/processed/test.csv --output artifacts/drift_report.json
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

DROP_COLUMNS = {"patient_id", "disease", "split", "feature_timestamp", "true_class"}
EPSILON = 1e-6
WARN_PSI = 0.10
DRIFT_PSI = 0.20


def psi_numeric(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index for a numeric feature."""
    reference = np.asarray(reference, dtype=float)
    current = np.asarray(current, dtype=float)
    reference = reference[~np.isnan(reference)]
    current = current[~np.isnan(current)]
    if len(reference) == 0 or len(current) == 0:
        return 0.0
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0
    ref_counts = np.histogram(reference, bins=edges)[0] / len(reference)
    cur_counts = np.histogram(current, bins=edges)[0] / len(current)
    ref_counts = np.clip(ref_counts, EPSILON, None)
    cur_counts = np.clip(cur_counts, EPSILON, None)
    return float(np.sum((cur_counts - ref_counts) * np.log(cur_counts / ref_counts)))


def psi_categorical(reference: pd.Series, current: pd.Series) -> float:
    """Population Stability Index for a categorical feature."""
    reference = reference.dropna().astype(str)
    current = current.dropna().astype(str)
    if reference.empty or current.empty:
        return 0.0
    categories = sorted(set(reference) | set(current))
    ref_prop = reference.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=EPSILON)
    cur_prop = current.value_counts(normalize=True).reindex(categories, fill_value=0).clip(lower=EPSILON)
    return float(np.sum((cur_prop - ref_prop) * np.log(cur_prop / ref_prop)))


def feature_drift(reference: pd.Series, current: pd.Series) -> dict:
    """PSI + KS for one feature, with a severity label."""
    if pd.api.types.is_numeric_dtype(reference) and pd.api.types.is_numeric_dtype(current):
        psi = psi_numeric(reference.to_numpy(), current.to_numpy())
        statistic, p_value = ks_2samp(
            reference.dropna().to_numpy(), current.dropna().to_numpy()
        )
        kind = "numeric"
        ks = float(statistic)
        ks_p = float(p_value)
    else:
        psi = psi_categorical(reference, current)
        kind = "categorical"
        ks = None
        ks_p = None
    severity = "drift" if psi >= DRIFT_PSI else "warning" if psi >= WARN_PSI else "stable"
    return {
        "kind": kind,
        "psi": float(psi),
        "ks_statistic": ks,
        "ks_p_value": ks_p,
        "severity": severity,
        "drifted": severity == "drift",
    }


def compute_drift(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str] | None = None
) -> dict:
    """Per-feature drift report between a reference and a current batch."""
    if features is None:
        features = [
            column
            for column in reference.columns
            if column in current.columns and column not in DROP_COLUMNS
        ]
    per_feature = {
        feature: feature_drift(reference[feature], current[feature]) for feature in features
    }
    max_psi = max((value["psi"] for value in per_feature.values()), default=0.0)
    drifted = [name for name, value in per_feature.items() if value["drifted"]]
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_reference": int(len(reference)),
        "n_current": int(len(current)),
        "features": per_feature,
        "max_psi": float(max_psi),
        "n_drifted": len(drifted),
        "drifted_features": drifted,
        "overall_status": "drift" if drifted else "warning" if max_psi >= WARN_PSI else "stable",
        "thresholds": {"warning": WARN_PSI, "drift": DRIFT_PSI},
    }


def to_prometheus(report: dict) -> str:
    """Expose the drift report in the Prometheus text format."""
    lines = [
        "# HELP rheuma_drift_psi Population Stability Index per feature",
        "# TYPE rheuma_drift_psi gauge",
    ]
    for feature, value in report["features"].items():
        lines.append(f'rheuma_drift_psi{{feature="{feature}"}} {value["psi"]:.6f}')
    lines += [
        "# HELP rheuma_drift_max_psi Maximum PSI across features",
        "# TYPE rheuma_drift_max_psi gauge",
        f"rheuma_drift_max_psi {report['max_psi']:.6f}",
        "# HELP rheuma_drift_features_total Number of features above the drift threshold",
        "# TYPE rheuma_drift_features_total gauge",
        f"rheuma_drift_features_total {report['n_drifted']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Feature drift report.")
    parser.add_argument("--reference", type=Path, default=Path("data/processed/train.csv"))
    parser.add_argument("--current", type=Path, default=Path("data/processed/test.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/drift_report.json"))
    parser.add_argument("--prometheus-textfile", type=Path, default=None)
    args = parser.parse_args()

    reference = pd.read_csv(args.reference)
    current = pd.read_csv(args.current)
    report = compute_drift(reference, current)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.prometheus_textfile:
        args.prometheus_textfile.parent.mkdir(parents=True, exist_ok=True)
        args.prometheus_textfile.write_text(to_prometheus(report), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("max_psi", "n_drifted", "overall_status")}, indent=2))


if __name__ == "__main__":
    main()
