"""Tests for split-conformal prediction sets."""
from __future__ import annotations

import numpy as np

from src.models.conformal import (
    aps_score_matrix,
    aps_scores,
    aps_sets,
    compare_global_vs_mondrian,
    compare_score_methods,
    conformal_quantile,
    conformal_report,
    mondrian_quantiles,
    nonconformity_scores,
)

CLASSES = ["a", "b", "c"]


def _data(n: int = 120, seed: int = 0):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 3))
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in proba])
    return proba, y


def test_nonconformity_scores_are_one_minus_true_probability() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1]])
    y = np.array([0, 1])
    np.testing.assert_allclose(nonconformity_scores(proba, y), [0.3, 0.2])


def test_conformal_quantile_uses_finite_sample_correction() -> None:
    scores = np.arange(1, 11) / 10
    q = conformal_quantile(scores, alpha=0.1)
    # level = ceil(11 * 0.9) / 10 = 1.0 -> maximum
    assert q == 1.0


def test_mondrian_has_one_quantile_per_class() -> None:
    proba, y = _data()
    quantiles = mondrian_quantiles(proba, y, alpha=0.1, class_order=CLASSES)
    assert set(quantiles) == set(CLASSES)
    assert all(0 <= value <= 1 for value in quantiles.values())


def test_global_set_contains_true_class_at_target_coverage() -> None:
    proba, y = _data(400)
    scores = nonconformity_scores(proba, y)
    q = conformal_quantile(scores, alpha=0.1)
    report = conformal_report(proba, y, q=q, class_order=CLASSES)
    assert report["empirical_coverage"] >= 0.85
    assert report["avg_set_size"] >= 1
    assert set(report["per_class"]) == set(CLASSES)


def test_mondrian_improves_minimum_class_coverage() -> None:
    proba, y = _data(400)
    result = compare_global_vs_mondrian(
        proba[:200], y[:200], proba[200:], y[200:], alpha=0.1, class_order=CLASSES
    )
    assert result["min_class_coverage_mondrian"] >= result["min_class_coverage_global"]


def test_compare_global_vs_mondrian_reports_both() -> None:
    proba, y = _data(300)
    result = compare_global_vs_mondrian(proba[:150], y[:150], proba[150:], y[150:], alpha=0.1, class_order=CLASSES)
    assert result["global"]["empirical_coverage"] >= 0.8
    assert result["mondrian"]["per_class"]
    assert result["min_class_coverage_mondrian"] >= result["min_class_coverage_global"]


def test_aps_scores_are_cumulative_mass() -> None:
    proba = np.array([[0.5, 0.3, 0.2]])
    matrix = aps_score_matrix(proba)
    np.testing.assert_allclose(matrix[0], [0.5, 0.8, 1.0])
    np.testing.assert_allclose(aps_scores(proba, np.array([0, 1, 2])[:1]), [0.5])
    np.testing.assert_allclose(aps_scores(proba, np.array([1])), [0.8])


def test_aps_sets_use_global_and_mondrian_thresholds() -> None:
    proba = np.array([[0.5, 0.3, 0.2]])
    global_sets = aps_sets(proba, q=0.8, class_order=CLASSES)
    assert global_sets.tolist() == [[True, True, False]]
    mondrian_sets = aps_sets(
        proba, q_by_class={"a": 0.5, "b": 0.8, "c": 1.0}, class_order=CLASSES
    )
    assert mondrian_sets.tolist() == [[True, True, True]]


def test_compare_score_methods_returns_four_rules() -> None:
    proba, y = _data(300)
    result = compare_score_methods(
        proba[:150], y[:150], proba[150:], y[150:], alpha=0.1, class_order=CLASSES
    )
    for key in ("lac_global", "lac_mondrian", "aps_global", "aps_mondrian"):
        assert key in result
        assert result[key]["avg_set_size"] >= 1
