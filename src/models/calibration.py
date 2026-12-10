"""Calibration, uncertainty and clinical-utility helpers.

Provides per-class isotonic calibration, calibration diagnostics (ECE/Brier),
an abstain band for low-margin predictions and one-vs-rest decision curves.
"""
from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression

from src.data.preprocessing import CLASS_ORDER


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def fit_per_class_isotonic(
    proba: np.ndarray, y: np.ndarray, min_samples: int = 20
) -> list[IsotonicRegression | None]:
    """Fit one isotonic calibrator per class; ``None`` for degenerate classes."""
    proba = np.asarray(proba)
    y = np.asarray(y)
    calibrators: list[IsotonicRegression | None] = []
    for idx in range(proba.shape[1]):
        target = (y == idx).astype(int)
        if target.sum() < min_samples or (1 - target).sum() < min_samples:
            calibrators.append(None)
            continue
        calibrator = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        calibrator.fit(proba[:, idx], target)
        calibrators.append(calibrator)
    return calibrators


def apply_calibrators(
    proba: np.ndarray, calibrators: list[IsotonicRegression | None] | None
) -> np.ndarray:
    """Apply per-class calibrators and renormalise each row."""
    proba = np.asarray(proba, dtype=float)
    if not calibrators:
        return proba
    out = proba.copy()
    for idx, calibrator in enumerate(calibrators):
        if calibrator is not None:
            out[:, idx] = calibrator.predict(proba[:, idx])
    out = np.clip(out, 1e-9, None)
    return out / out.sum(axis=1, keepdims=True)


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> float:
    """Mean one-vs-rest ECE across classes."""
    y = np.asarray(y)
    proba = np.asarray(proba)
    values = []
    for idx in range(proba.shape[1]):
        p = proba[:, idx]
        target = (y == idx).astype(float)
        edges = np.linspace(0, 1, n_bins + 1)
        total = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            mask = (p >= lo) & (p < hi if hi < 1 else p <= hi)
            if mask.any():
                total += mask.mean() * abs(p[mask].mean() - target[mask].mean())
        values.append(total)
    return float(np.mean(values))


def brier_multiclass(y: np.ndarray, proba: np.ndarray) -> float:
    """Mean squared error against the one-hot target."""
    one_hot = np.eye(proba.shape[1])[np.asarray(y)]
    return float(((np.asarray(proba) - one_hot) ** 2).mean())


# --------------------------------------------------------------------------- #
# abstain band
# --------------------------------------------------------------------------- #
def top1_confidence(proba: np.ndarray) -> np.ndarray:
    return np.asarray(proba).max(axis=1)


def top1_margin(proba: np.ndarray) -> np.ndarray:
    """Difference between the best and the second-best probability."""
    ordered = np.sort(np.asarray(proba), axis=1)
    return ordered[:, -1] - ordered[:, -2]


def abstain_report(proba: np.ndarray, y: np.ndarray, threshold: float) -> dict:
    """Error rates with and without deferral for a margin threshold."""
    margins = top1_margin(proba)
    correct = np.asarray(proba).argmax(axis=1) == np.asarray(y)
    deferred = margins < threshold
    return {
        "threshold": float(threshold),
        "deferral_rate": float(deferred.mean()),
        "error_rate_deferred": float(1 - correct[deferred].mean()) if deferred.any() else None,
        "error_rate_kept": float(1 - correct[~deferred].mean()) if (~deferred).any() else None,
        "n_deferred": int(deferred.sum()),
        "n_errors_captured": int((~correct & deferred).sum()),
        "n_errors_total": int((~correct).sum()),
    }


def choose_abstain_margin(
    proba: np.ndarray, y: np.ndarray, max_deferral: float = 0.10
) -> dict:
    """Pick the margin threshold that best separates errors from correct calls.

    Constrained to a maximum deferral rate (default 10%) so the clinician is not
    flooded with "needs review" cases.
    """
    margins = top1_margin(proba)
    candidates = np.unique(np.round(np.quantile(margins, np.linspace(0, 1, 101)), 4))
    best = None
    curve = []
    for threshold in candidates:
        report = abstain_report(proba, y, float(threshold))
        if report["deferral_rate"] > max_deferral + 1e-12:
            continue
        if report["error_rate_deferred"] is None or report["error_rate_kept"] is None:
            continue
        if report["error_rate_deferred"] <= report["error_rate_kept"]:
            continue
        # Expected share of all errors captured by the deferral, without
        # rewarding a single deferred case with a degenerate threshold.
        utility = report["deferral_rate"] * report["error_rate_deferred"]
        curve.append({**report, "utility": float(utility)})
        if best is None or utility > best["utility"]:
            best = {**report, "utility": float(utility)}
    if best is None:
        best = abstain_report(proba, y, 0.0)
        best["utility"] = 0.0
    best["max_deferral"] = max_deferral
    best["curve"] = curve
    return best


# --------------------------------------------------------------------------- #
# decision curves
# --------------------------------------------------------------------------- #
def decision_curve_binary(
    y_binary: np.ndarray, proba: np.ndarray, n_points: int = 60
) -> dict:
    """Net benefit of the model, treat-all and treat-none for one class."""
    y_binary = np.asarray(y_binary).astype(int)
    proba = np.asarray(proba)
    prevalence = float(y_binary.mean())
    thresholds = np.linspace(0.01, 0.6, n_points)
    rows = []
    for pt in thresholds:
        weight = pt / (1 - pt)
        pred = proba >= pt
        tp = float((pred & (y_binary == 1)).sum()) / len(y_binary)
        fp = float((pred & (y_binary == 0)).sum()) / len(y_binary)
        net_model = tp - fp * weight
        net_all = prevalence - (1 - prevalence) * weight
        rows.append(
            {
                "threshold": float(pt),
                "model": float(net_model),
                "treat_all": float(net_all),
                "treat_none": 0.0,
            }
        )
    best = max(rows, key=lambda row: row["model"])
    return {
        "prevalence": prevalence,
        "max_net_benefit": best["model"],
        "at_threshold": best["threshold"],
        "curve": rows,
    }


def decision_curve_report(
    proba: np.ndarray, y: np.ndarray, class_order: list[str] | None = None
) -> dict:
    """One-vs-rest decision curves for every class."""
    class_order = class_order or list(CLASS_ORDER)
    return {
        name: decision_curve_binary((np.asarray(y) == idx).astype(int), np.asarray(proba)[:, idx])
        for idx, name in enumerate(class_order)
    }
