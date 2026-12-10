"""Tests for the offline A/B statistics."""
from __future__ import annotations

import numpy as np
from scipy.stats import binomtest

from src.models.ab_test import (
    bootstrap_macro_recall_delta,
    cohens_h,
    label_metrics,
    mcnemar,
)


def test_mcnemar_matches_exact_binomial() -> None:
    result = mcnemar(np.array([True] * 5 + [False] * 15), np.array([False] * 5 + [True] * 15))
    assert result["champion_only_correct"] == 5
    assert result["challenger_only_correct"] == 15
    assert result["p_value"] == binomtest(5, 20, 0.5).pvalue


def test_mcnemar_without_discordant_pairs() -> None:
    result = mcnemar(np.array([True, False]), np.array([True, False]))
    assert result["discordant_pairs"] == 0
    assert result["p_value"] == 1.0


def test_cohens_h_direction() -> None:
    assert cohens_h(0.5, 0.6) > 0
    assert cohens_h(0.6, 0.5) < 0
    assert cohens_h(0.5, 0.5) == 0


def test_label_metrics_perfect_predictions() -> None:
    y = np.array([0, 1, 2, 3, 4, 5, 6, 0, 1])
    top3 = [[int(v)] * 3 for v in y]
    result = label_metrics(y, y, top3)
    assert result["macro_recall"] == 1.0
    assert result["macro_f1"] == 1.0
    assert result["top3_hit_rate"] == 1.0
    assert result["macro_fpr_ovr"] == 0.0


def test_bootstrap_delta_is_positive_when_challenger_is_better() -> None:
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(3), 80)
    pred_a = y.copy()
    flip = rng.choice(len(y), size=60, replace=False)
    pred_a[flip] = (pred_a[flip] + 1) % 3
    pred_b = y.copy()
    result = bootstrap_macro_recall_delta(y, pred_a, pred_b, n_boot=200, seed=1)
    assert result["mean"] > 0
    assert result["ci_low"] <= result["mean"] <= result["ci_high"]
    assert result["n_bootstrap"] == 200
