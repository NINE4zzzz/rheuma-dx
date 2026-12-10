"""Tests for calibration, abstain and decision-curve helpers."""
from __future__ import annotations

import numpy as np

from src.models.calibration import (
    abstain_report,
    apply_calibrators,
    brier_multiclass,
    choose_abstain_margin,
    decision_curve_binary,
    expected_calibration_error,
    fit_per_class_isotonic,
    top1_margin,
)


def _data(n: int = 400, seed: int = 3):
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 3))
    proba = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    y = np.array([rng.choice(3, p=row) for row in proba])
    return proba, y


def test_calibrators_keep_rows_normalised() -> None:
    proba, y = _data()
    calibrators = fit_per_class_isotonic(proba, y)
    out = apply_calibrators(proba, calibrators)
    assert out.shape == proba.shape
    np.testing.assert_allclose(out.sum(axis=1), 1.0, atol=1e-9)
    assert ((out >= 0) & (out <= 1)).all()


def test_perfect_calibration_has_lower_ece_than_overconfidence() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, size=1000)
    calibrated = np.eye(3)[y]
    wrong = (y + 1) % 3
    overconfident = np.eye(3)[wrong] * 0.99 + 0.01 / 3
    assert expected_calibration_error(y, calibrated) < expected_calibration_error(y, overconfident)


def test_brier_is_zero_for_perfect_predictions() -> None:
    y = np.array([0, 1, 2])
    proba = np.eye(3)
    assert brier_multiclass(y, proba) == 0.0


def test_top1_margin() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.5, 0.45, 0.05]])
    np.testing.assert_allclose(top1_margin(proba), [0.5, 0.05])


def test_abstain_report_and_choice_respect_deferral_cap() -> None:
    proba, y = _data(600)
    report = abstain_report(proba, y, 0.1)
    assert 0 <= report["deferral_rate"] <= 1
    choice = choose_abstain_margin(proba, y, max_deferral=0.10)
    assert choice["deferral_rate"] <= 0.10 + 1e-9
    assert 0 <= choice["threshold"] <= 1


def test_decision_curve_returns_net_benefit() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, size=300)
    proba = np.clip(0.5 + 0.3 * (y - 0.5) + rng.normal(0, 0.15, size=300), 0, 1)
    curve = decision_curve_binary(y, proba)
    assert curve["prevalence"] == y.mean()
    assert curve["max_net_benefit"] >= max(row["treat_all"] for row in curve["curve"]) - 1e-9
    assert len(curve["curve"]) == 60
