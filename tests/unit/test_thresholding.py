"""Tests for cost-sensitive thresholding."""
from __future__ import annotations

import numpy as np

from src.models.thresholding import apply_thresholds, macro_fpr, tune_thresholds


def test_default_thresholds_equal_argmax() -> None:
    rng = np.random.RandomState(0)
    proba = rng.dirichlet(np.ones(7), size=50)
    thresholds = {f"c{i}": 1.01 for i in range(7)}
    names = [f"c{i}" for i in range(7)]
    np.testing.assert_array_equal(
        apply_thresholds(proba, thresholds, names), proba.argmax(axis=1)
    )


def test_macro_fpr_perfect_predictions_is_zero() -> None:
    y = np.array([0, 1, 2, 0, 1, 2])
    assert macro_fpr(y, y.copy(), 3) == 0.0


def test_tuning_recovers_a_never_predicted_class() -> None:
    y = np.repeat([0, 1, 2], 30)
    proba = np.zeros((len(y), 3))
    proba[:30] = [0.60, 0.25, 0.15]
    proba[30:60] = [0.30, 0.55, 0.15]
    proba[60:] = [0.40, 0.35, 0.25]  # class 2 is never the argmax
    names = ["a", "b", "c"]

    default_recall = np.mean(
        [
            (apply_thresholds(proba, {n: 1.01 for n in names}, names)[y == i] == i).mean()
            for i in range(3)
        ]
    )
    result = tune_thresholds(y, proba, names, max_fpr=0.2)
    assert result["val_metrics"]["macro_recall"] > default_recall
    assert result["val_metrics"]["macro_recall"] == 1.0
    assert result["val_metrics"]["macro_fpr"] <= 0.2
    assert result["thresholds"]["c"] < 1.0


def test_tuned_thresholds_do_not_increase_fpr_beyond_cap() -> None:
    rng = np.random.RandomState(1)
    y = rng.choice(3, size=200, p=[0.6, 0.3, 0.1])
    proba = rng.dirichlet([2, 2, 2], size=200)
    proba[np.arange(200), y] += 0.5
    proba /= proba.sum(axis=1, keepdims=True)
    result = tune_thresholds(y, proba, ["a", "b", "c"], max_fpr=0.15)
    assert result["val_metrics"]["macro_fpr"] <= 0.15 + 1e-9
