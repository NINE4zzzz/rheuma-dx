"""Tests for the fairness audit and group-threshold search."""
from __future__ import annotations

import numpy as np

from src.models.fairness import (
    eo_inference,
    evaluate_group_overrides,
    holm,
    tune_group_thresholds,
)

CLASSES = ["a", "b", "c"]


def _synthetic(n_per_class: int = 60, seed: int = 0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(3), n_per_class)
    groups = rng.choice(["g1", "g2"], size=len(y))
    pred = y.copy()
    # Inject errors only in g2 for class b.
    mask = (groups == "g2") & (y == 1)
    pred[mask] = 0
    proba = np.full((len(y), 3), 0.1)
    proba[np.arange(len(y)), pred] = 0.8
    return y, pred, groups, proba


def test_holm_correction() -> None:
    result = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert result["a"]["reject"] is True
    assert result["b"]["reject"] is False
    assert result["b"]["p_adjusted"] == result["c"]["p_adjusted"] == 0.06


def test_eo_inference_reports_ci_and_corrected_p_values() -> None:
    y, pred, groups, _ = _synthetic()
    result = eo_inference(y, pred, groups, CLASSES, n_boot=40, n_perm=40)
    assert result["groups"] == ["g1", "g2"]
    assert 0 <= result["max_p_permutation"] <= 1
    assert result["max_ci_low"] <= result["max_equalized_odds_diff"] <= result["max_ci_high"] + 1e-9
    for value in result["per_class"].values():
        assert value["ci_low"] <= value["equalized_odds_diff"] <= value["ci_high"]
        assert 0 <= value["p_holm"] <= 1


def test_evaluate_group_overrides_baseline() -> None:
    y, _, groups, proba = _synthetic()
    thresholds = {name: 1.01 for name in CLASSES}
    result = evaluate_group_overrides(y, proba, thresholds, None, groups, CLASSES)
    assert 0 <= result["macro_recall"] <= 1
    assert "per_class_recall" in result


def test_tune_group_thresholds_returns_structure() -> None:
    y, _, groups, proba = _synthetic()
    thresholds = {name: 1.01 for name in CLASSES}
    result = tune_group_thresholds(
        y, proba, thresholds, groups, "b", CLASSES, max_recall_drop=1.0, grid=[0.2, 0.5, 1.01]
    )
    assert result["target_class"] == "b"
    assert "validation" in result and "baseline_validation" in result
    assert isinstance(result["overrides"], dict)
