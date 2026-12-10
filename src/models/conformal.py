"""Split-conformal prediction sets: global (LAC) and Mondrian (class-conditional).

The score is ``1 - p(true class)``.  The global variant uses one quantile for
every class; the Mondrian variant computes a separate quantile per class so that
coverage is guaranteed within each diagnosis rather than only on average.
"""
from __future__ import annotations

import numpy as np

from src.data.preprocessing import CLASS_ORDER


def nonconformity_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Score ``1 - p(true class)`` for every calibration row."""
    proba = np.asarray(proba)
    y = np.asarray(y)
    return 1.0 - proba[np.arange(len(y)), y]


def conformal_quantile(scores: np.ndarray, alpha: float = 0.10) -> float:
    """Finite-sample split-conformal quantile with the ``(n + 1)`` correction."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    if n == 0:
        raise ValueError("conformal_quantile requires at least one score")
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def mondrian_quantiles(
    proba: np.ndarray,
    y: np.ndarray,
    alpha: float = 0.10,
    class_order: list[str] | None = None,
) -> dict[str, float]:
    """One conformal quantile per class, falling back to the global quantile."""
    class_order = class_order or list(CLASS_ORDER)
    scores = nonconformity_scores(proba, y)
    global_q = conformal_quantile(scores, alpha)
    out: dict[str, float] = {}
    for idx, name in enumerate(class_order):
        class_scores = scores[np.asarray(y) == idx]
        out[name] = conformal_quantile(class_scores, alpha) if len(class_scores) else global_q
    return out


def conformal_sets(
    proba: np.ndarray,
    q: float | None = None,
    q_by_class: dict[str, float] | None = None,
    class_order: list[str] | None = None,
) -> np.ndarray:
    """Boolean ``(n, k)`` matrix: is class ``j`` included for row ``i``?

    Exactly one of ``q`` (global) or ``q_by_class`` (Mondrian) must be supplied.
    """
    proba = np.asarray(proba)
    class_order = class_order or list(CLASS_ORDER)
    if q_by_class is not None:
        thresholds = np.array([1.0 - q_by_class[c] for c in class_order])
        return proba >= thresholds[None, :]
    if q is None:
        raise ValueError("provide q or q_by_class")
    return proba >= (1.0 - float(q))


def conformal_report(
    proba: np.ndarray,
    y: np.ndarray,
    q: float | None = None,
    q_by_class: dict[str, float] | None = None,
    class_order: list[str] | None = None,
) -> dict:
    """Coverage (overall and per class) and set size for the LAC rule."""
    class_order = class_order or list(CLASS_ORDER)
    sets = conformal_sets(proba, q=q, q_by_class=q_by_class, class_order=class_order)
    return report_from_sets(sets, y, class_order, q=q, q_by_class=q_by_class)


def report_from_sets(
    sets: np.ndarray,
    y: np.ndarray,
    class_order: list[str] | None = None,
    q: float | None = None,
    q_by_class: dict[str, float] | None = None,
) -> dict:
    """Coverage and set-size report from a boolean ``(n, k)`` set matrix."""
    class_order = class_order or list(CLASS_ORDER)
    y = np.asarray(y)
    sizes = sets.sum(axis=1)
    per_class = {}
    for idx, name in enumerate(class_order):
        mask = y == idx
        per_class[name] = {
            "coverage": float(sets[mask, idx].mean()) if mask.any() else None,
            "avg_set_size": float(sizes[mask].mean()) if mask.any() else None,
            "n": int(mask.sum()),
        }
    return {
        "q": q,
        "q_by_class": q_by_class,
        "target_coverage": None,
        "empirical_coverage": float(sets[np.arange(len(y)), y].mean()),
        "avg_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)),
        "per_class": per_class,
    }


# --------------------------------------------------------------------------- #
# APS (adaptive prediction sets): cumulative probability mass
# --------------------------------------------------------------------------- #
def aps_score_matrix(proba: np.ndarray) -> np.ndarray:
    """Score of every class = cumulative mass up to and including that class."""
    proba = np.asarray(proba)
    order = np.argsort(-proba, axis=1)
    cumulative = np.cumsum(np.take_along_axis(proba, order, axis=1), axis=1)
    scores = np.empty_like(proba)
    rows = np.arange(len(proba))[:, None]
    scores[rows, order] = cumulative
    return scores


def aps_scores(proba: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Non-conformity score of the true class under APS."""
    matrix = aps_score_matrix(proba)
    return matrix[np.arange(len(y)), np.asarray(y)]


def aps_sets(
    proba: np.ndarray,
    q: float | None = None,
    q_by_class: dict[str, float] | None = None,
    class_order: list[str] | None = None,
) -> np.ndarray:
    """Boolean set matrix for APS with a global or Mondrian quantile."""
    class_order = class_order or list(CLASS_ORDER)
    scores = aps_score_matrix(proba)
    if q_by_class is not None:
        thresholds = np.array([q_by_class[c] for c in class_order])
        sets = scores <= thresholds[None, :]
    elif q is not None:
        sets = scores <= float(q)
    else:
        raise ValueError("provide q or q_by_class")
    empty = ~sets.any(axis=1)
    if empty.any():
        sets[empty, np.asarray(proba)[empty].argmax(axis=1)] = True
    return sets


def compare_score_methods(
    proba_cal: np.ndarray,
    y_cal: np.ndarray,
    proba_eval: np.ndarray,
    y_eval: np.ndarray,
    alpha: float = 0.10,
    class_order: list[str] | None = None,
) -> dict:
    """Compare LAC and APS, each with global and Mondrian quantiles."""
    class_order = class_order or list(CLASS_ORDER)
    lac_scores = nonconformity_scores(proba_cal, y_cal)
    aps_cal_scores = aps_scores(proba_cal, y_cal)

    lac_q = conformal_quantile(lac_scores, alpha)
    aps_q = conformal_quantile(aps_cal_scores, alpha)
    lac_q_class = mondrian_quantiles(proba_cal, y_cal, alpha, class_order)

    def mondrian(scores: np.ndarray) -> dict[str, float]:
        global_q = conformal_quantile(scores, alpha)
        return {
            name: conformal_quantile(scores[np.asarray(y_cal) == idx], alpha)
            if (np.asarray(y_cal) == idx).any()
            else global_q
            for idx, name in enumerate(class_order)
        }

    aps_q_class = mondrian(aps_cal_scores)
    reports = {
        "lac_global": report_from_sets(
            conformal_sets(proba_eval, q=lac_q, class_order=class_order), y_eval, class_order, q=lac_q
        ),
        "lac_mondrian": report_from_sets(
            conformal_sets(proba_eval, q_by_class=lac_q_class, class_order=class_order),
            y_eval, class_order, q_by_class=lac_q_class,
        ),
        "aps_global": report_from_sets(
            aps_sets(proba_eval, q=aps_q, class_order=class_order), y_eval, class_order, q=aps_q
        ),
        "aps_mondrian": report_from_sets(
            aps_sets(proba_eval, q_by_class=aps_q_class, class_order=class_order),
            y_eval, class_order, q_by_class=aps_q_class,
        ),
    }
    for report in reports.values():
        report["target_coverage"] = 1 - alpha
        report["min_class_coverage"] = min(
            value["coverage"] for value in report["per_class"].values() if value["coverage"] is not None
        )
    return {"alpha": alpha, "calibration_n": int(len(y_cal)), "evaluation_n": int(len(y_eval)), **reports}


def compare_global_vs_mondrian(
    proba_cal: np.ndarray,
    y_cal: np.ndarray,
    proba_eval: np.ndarray,
    y_eval: np.ndarray,
    alpha: float = 0.10,
    class_order: list[str] | None = None,
) -> dict:
    """Fit both rules on calibration data and compare them on evaluation data."""
    class_order = class_order or list(CLASS_ORDER)
    scores = nonconformity_scores(proba_cal, y_cal)
    q_global = conformal_quantile(scores, alpha)
    q_by_class = mondrian_quantiles(proba_cal, y_cal, alpha, class_order)
    global_report = conformal_report(proba_eval, y_eval, q=q_global, class_order=class_order)
    mondrian_report = conformal_report(
        proba_eval, y_eval, q_by_class=q_by_class, class_order=class_order
    )
    global_report["target_coverage"] = 1 - alpha
    mondrian_report["target_coverage"] = 1 - alpha
    return {
        "alpha": alpha,
        "calibration_n": int(len(y_cal)),
        "evaluation_n": int(len(y_eval)),
        "global": global_report,
        "mondrian": mondrian_report,
        "min_class_coverage_global": min(
            v["coverage"] for v in global_report["per_class"].values() if v["coverage"] is not None
        ),
        "min_class_coverage_mondrian": min(
            v["coverage"] for v in mondrian_report["per_class"].values() if v["coverage"] is not None
        ),
    }
