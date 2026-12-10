"""Fairness auditing and equalized-odds post-processing.

Adds inference (bootstrap CI, permutation p-values, Holm correction) on top of
:func:`src.models.evaluation.equalized_odds`, plus a validation-only search for
group-specific decision thresholds.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data.preprocessing import CLASS_ORDER
from src.models.evaluation import equalized_odds
from src.models.thresholding import apply_group_thresholds, apply_thresholds, macro_fpr

EO_GRID = [round(x, 2) for x in np.arange(0.05, 0.85, 0.05)]


def holm(p_values: dict[str, float], alpha: float = 0.05) -> dict[str, dict]:
    """Holm-Bonferroni correction for a family of p-values."""
    items = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, dict] = {}
    previous = 0.0
    for rank, (name, p) in enumerate(items):
        adjusted = min(1.0, max(previous, (m - rank) * p))
        previous = adjusted
        out[name] = {"p_value": float(p), "p_adjusted": float(adjusted), "reject": adjusted < alpha}
    return out


def _per_class_eo(
    y: np.ndarray,
    pred: np.ndarray,
    groups: np.ndarray,
    class_order: list[str] | None = None,
) -> dict[str, float]:
    result = equalized_odds(y, pred, pd.Series(groups), class_names=class_order)
    return {name: value["equalized_odds_diff"] for name, value in result["per_class"].items()}


def eo_inference(
    y: np.ndarray,
    pred: np.ndarray,
    groups: pd.Series | np.ndarray,
    class_order: list[str] | None = None,
    n_boot: int = 1000,
    n_perm: int = 500,
    seed: int = 42,
) -> dict:
    """Per-class equalized-odds difference with CI, permutation p-value and Holm."""
    class_order = class_order or list(CLASS_ORDER)
    y = np.asarray(y)
    pred = np.asarray(pred)
    groups = np.asarray(pd.Series(groups))

    observed = _per_class_eo(y, pred, groups, class_order)
    overall = equalized_odds(y, pred, pd.Series(groups), class_names=class_order)
    rng = np.random.default_rng(seed)

    # Stratified bootstrap: resample within (group, class) cells.
    strata = [np.flatnonzero((groups == g) & (y == c)) for g in np.unique(groups) for c in np.unique(y)]
    strata = [s for s in strata if len(s)]
    boot: dict[str, list[float]] = {name: [] for name in class_order}
    boot_max = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(s, len(s), replace=True) for s in strata])
        values = _per_class_eo(y[idx], pred[idx], groups[idx], class_order)
        for name in class_order:
            boot[name].append(values[name])
        boot_max.append(max(values.values()))

    # Permutation test: shuffle group labels inside each true class.
    perm: dict[str, list[float]] = {name: [] for name in class_order}
    perm_max = []
    for _ in range(n_perm):
        shuffled = groups.copy()
        for c in np.unique(y):
            mask = np.flatnonzero(y == c)
            shuffled[mask] = rng.permutation(shuffled[mask])
        values = _per_class_eo(y, pred, shuffled, class_order)
        for name in class_order:
            perm[name].append(values[name])
        perm_max.append(max(values.values()))

    p_raw = {}
    per_class = {}
    for name in class_order:
        draws = np.asarray(boot[name])
        null = np.asarray(perm[name])
        p = (1 + int((null >= observed[name]).sum())) / (n_perm + 1)
        p_raw[name] = p
        per_class[name] = {
            "equalized_odds_diff": float(observed[name]),
            "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)),
            "p_permutation": float(p),
        }
    adjusted = holm(p_raw)
    for name in class_order:
        per_class[name].update(
            {"p_holm": adjusted[name]["p_adjusted"], "reject_holm": adjusted[name]["reject"]}
        )

    max_null = np.asarray(perm_max)
    return {
        "groups": [str(g) for g in np.unique(groups)],
        "max_equalized_odds_diff": overall["max_equalized_odds_diff"],
        "max_ci_low": float(np.percentile(boot_max, 2.5)),
        "max_ci_high": float(np.percentile(boot_max, 97.5)),
        "max_p_permutation": float(
            (1 + int((max_null >= overall["max_equalized_odds_diff"]).sum())) / (n_perm + 1)
        ),
        "macro_equalized_odds_diff": overall["macro_equalized_odds_diff"],
        "per_class": per_class,
        "n_boot": n_boot,
        "n_perm": n_perm,
    }


def evaluate_group_overrides(
    y: np.ndarray,
    proba: np.ndarray,
    base_thresholds: dict,
    overrides: dict | None,
    group_values: list[str] | np.ndarray,
    class_order: list[str] | None = None,
) -> dict:
    """Macro metrics for global thresholds or per-group overrides."""
    class_order = class_order or list(CLASS_ORDER)
    pred = (
        apply_group_thresholds(proba, base_thresholds, overrides, list(group_values), class_order)
        if overrides
        else apply_thresholds(proba, base_thresholds, class_order)
    )
    cm = confusion_matrix(y, pred, labels=list(range(len(class_order))))
    support = np.clip(cm.sum(axis=1), 1, None)
    recall = np.diag(cm) / support
    eo = equalized_odds(y, pred, pd.Series(group_values))
    return {
        "macro_recall": float(recall.mean()),
        "min_class_recall": float(recall.min()),
        "macro_fpr": float(macro_fpr(y, pred, len(class_order))),
        "max_equalized_odds_diff": float(eo["max_equalized_odds_diff"]),
        "macro_equalized_odds_diff": float(eo["macro_equalized_odds_diff"]),
        "per_class_recall": {name: float(recall[i]) for i, name in enumerate(class_order)},
    }


def tune_group_thresholds(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    base_thresholds: dict,
    group_values: list[str] | np.ndarray,
    target_class: str,
    class_order: list[str] | None = None,
    max_recall_drop: float = 0.01,
    grid: list[float] | None = None,
    initial_thresholds: dict[str, float] | None = None,
) -> dict:
    """Coordinate search of per-group thresholds for one class on validation.

    Only candidates that keep macro-recall within ``max_recall_drop`` of the
    baseline are considered; among them the lowest max equalized-odds wins.
    ``initial_thresholds`` seeds the search (e.g. existing sex thresholds).
    """
    class_order = class_order or list(CLASS_ORDER)
    grid = grid or EO_GRID
    groups = np.asarray(group_values)
    baseline = evaluate_group_overrides(y_val, proba_val, base_thresholds, None, groups, class_order)

    unique_groups = [g for g in pd.Series(groups).dropna().unique()]
    current = {
        g: (initial_thresholds or {}).get(g, base_thresholds.get(target_class, 1.01))
        for g in unique_groups
    }
    initial_overrides = {g: {target_class: v} for g, v in current.items()} if initial_thresholds else {}
    initial_metrics = (
        evaluate_group_overrides(y_val, proba_val, base_thresholds, initial_overrides, groups, class_order)
        if initial_overrides
        else baseline
    )
    if initial_metrics["max_equalized_odds_diff"] < baseline["max_equalized_odds_diff"] - 1e-9:
        best: dict[str, Any] = {
            "overrides": initial_overrides,
            "validation": initial_metrics,
            "target_class": target_class,
            "adopted": False,
        }
    else:
        current = {g: base_thresholds.get(target_class, 1.01) for g in unique_groups}
        best = {
            "overrides": {},
            "validation": baseline,
            "target_class": target_class,
            "adopted": False,
        }

    improved = True
    passes = 0
    while improved and passes < 2:
        improved = False
        passes += 1
        for group in unique_groups:
            for value in grid:
                trial = dict(current)
                trial[group] = value
                overrides = {g: {target_class: v} for g, v in trial.items()}
                metrics = evaluate_group_overrides(
                    y_val, proba_val, base_thresholds, overrides, groups, class_order
                )
                if metrics["macro_recall"] < baseline["macro_recall"] - max_recall_drop:
                    continue
                if metrics["max_equalized_odds_diff"] < best["validation"]["max_equalized_odds_diff"] - 1e-9:
                    best = {
                        "overrides": overrides,
                        "validation": metrics,
                        "target_class": target_class,
                        "adopted": False,
                    }
                    current = trial
                    improved = True
    best["baseline_validation"] = baseline
    best["adopted"] = bool(
        best["validation"]["max_equalized_odds_diff"]
        < baseline["max_equalized_odds_diff"] - 0.02
    )
    return best
