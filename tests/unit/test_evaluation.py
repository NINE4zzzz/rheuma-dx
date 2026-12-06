"""Tests for evaluation helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.evaluation import (
    compute_metrics,
    equalized_odds,
    latency_stats,
    plot_confusion_matrix,
    plot_model_comparison,
    update_metrics,
)


def _toy():
    y_true = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
    y_pred = np.array([0, 1, 2, 0, 1, 1, 0, 0, 2, 0])
    proba = np.full((len(y_true), 3), 0.1)
    proba[np.arange(len(y_true)), y_pred] = 0.8
    proba /= proba.sum(axis=1, keepdims=True)
    return y_true, y_pred, proba


def test_compute_metrics_perfect_prediction() -> None:
    y = np.array([0, 1, 2, 0, 1, 2])
    proba = np.eye(3)[y]
    m = compute_metrics(y, y, proba, class_names=["a", "b", "c"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["macro_fpr_ovr"] == 0.0
    assert m["roc_auc_ovr_macro"] == 1.0
    assert set(m["per_class"]) == {"a", "b", "c"}


def test_compute_metrics_with_errors() -> None:
    y, pred, proba = _toy()
    m = compute_metrics(y, pred, proba, class_names=["a", "b", "c"])
    assert 0 < m["macro_f1"] < 1
    assert m["macro_fpr_ovr"] > 0
    assert len(m["confusion_matrix"]) == 3


def test_equalized_odds_perfect_is_zero() -> None:
    y = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2])
    groups = pd.Series(["M", "M", "M", "F", "F", "F"] * 2)
    result = equalized_odds(y, y.copy(), groups, class_names=["a", "b", "c"])
    assert result["max_equalized_odds_diff"] == 0.0
    assert set(result["groups"]) == {"M", "F"}


def test_equalized_odds_detects_bias() -> None:
    y = np.array([0, 0, 1, 1, 0, 0, 1, 1])
    pred = np.array([0, 0, 1, 1, 1, 1, 0, 0])  # group F is inverted
    groups = pd.Series(["M"] * 4 + ["F"] * 4)
    result = equalized_odds(y, pred, groups, class_names=["a", "b"])
    assert result["max_equalized_odds_diff"] > 0.5


def test_latency_stats() -> None:
    out = latency_stats(lambda: sum(range(100)), n_runs=20, warmup=2)
    assert out["n_runs"] == 20
    assert out["p95_ms"] >= out["p50_ms"] > 0


def test_update_metrics_merges(tmp_path) -> None:
    path = tmp_path / "metrics.json"
    update_metrics("a", {"x": 1}, path)
    merged = update_metrics("b", {"y": 2}, path)
    assert merged == {"a": {"x": 1}, "b": {"y": 2}}


def test_plots_are_written(tmp_path) -> None:
    cm = [[5, 1], [2, 6]]
    plot_confusion_matrix(cm, ["a", "b"], tmp_path / "cm.png")
    assert (tmp_path / "cm.png").stat().st_size > 0
    results = pd.DataFrame(
        {
            "model": ["m1", "m2"],
            "macro_f1": [0.8, 0.9],
            "macro_recall": [0.7, 0.85],
        }
    )
    plot_model_comparison(results, tmp_path / "cmp.png")
    assert (tmp_path / "cmp.png").stat().st_size > 0
