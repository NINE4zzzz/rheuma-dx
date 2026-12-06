"""Tests for final-model helper functions (calibration, SHAP, plots, fairness)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import CLASS_ORDER, MODEL_FEATURES
from src.models import train_final as tf


def test_apply_temperature_identity_and_normalisation() -> None:
    proba = np.array([[0.7, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]])
    np.testing.assert_allclose(tf.apply_temperature(proba, 1.0), proba)
    out = tf.apply_temperature(proba, 2.0)
    assert np.isclose(out.sum(), 1.0)
    assert out.max() < proba.max()


def test_fit_temperature_returns_positive() -> None:
    rng = np.random.RandomState(0)
    y = rng.randint(0, 7, 200)
    proba = rng.dirichlet(np.ones(7), size=200)
    temperature = tf.fit_temperature(proba, y)
    assert 0.5 <= temperature <= 5.0


def test_ece_and_brier_perfect_predictions() -> None:
    y = np.array([0, 1, 2, 3, 4, 5, 6])
    proba = np.eye(7)[y]
    assert tf.expected_calibration_error(y, proba) == pytest.approx(0.0, abs=1e-6)
    assert tf.multiclass_brier(y, proba) == pytest.approx(0.0)


def test_shap_matrix_handles_list_and_3d_layouts() -> None:
    class FakeExplainer:
        def __init__(self, payload):
            self.payload = payload

        def shap_values(self, X):  # noqa: N803 - mirrors shap's API
            return self.payload

    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(5, 4), columns=list("abcd"))
    arr = rng.rand(5, 4, 3)
    out = tf.shap_matrix(FakeExplainer(arr), X)
    assert out.shape == (5, 4, 3)
    out_list = tf.shap_matrix(FakeExplainer([arr[:, :, c] for c in range(3)]), X)
    assert out_list.shape == (5, 4, 3)
    out_classes_first = tf.shap_matrix(FakeExplainer(np.transpose(arr, (2, 0, 1))), X)
    assert out_classes_first.shape == (5, 4, 3)
    with pytest.raises(ValueError):
        tf.shap_matrix(FakeExplainer(rng.rand(3, 2)), X)


def test_plotting_helpers_write_files(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(tf, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(tf, "SHAP_DIR", tmp_path)
    rng = np.random.RandomState(0)
    X = pd.DataFrame(rng.rand(30, len(MODEL_FEATURES)), columns=MODEL_FEATURES)
    shap_arr = rng.rand(30, len(MODEL_FEATURES), 7) - 0.5
    y = rng.randint(0, 7, 30)
    proba = rng.dirichlet(np.ones(7), size=30)
    pred = proba.argmax(axis=1)

    top = tf.plot_shap_global(shap_arr, X)
    assert len(top) == 10
    tf.plot_shap_dependence(shap_arr, X, top)
    tf.plot_local_examples(shap_arr, X, pred)
    tf.plot_roc_pr(y, proba)
    calibration = tf.plot_reliability(y, proba, proba)
    assert "ece_before" in calibration and "brier_after" in calibration
    assert len(list(tmp_path.iterdir())) > 5


def test_fairness_audit_reports_zero_for_perfect_predictions() -> None:
    test = pd.DataFrame({"gender": ["Male", "Female"] * 20, "age": [30, 70] * 20})
    y = np.array([0, 1] * 20)
    out = tf.fairness_audit(test, y, y.copy())
    assert out["sex"]["max_equalized_odds_diff"] == 0.0
    assert out["age_group"]["max_equalized_odds_diff"] == 0.0
    assert set(out["sex"]["groups"]) == {"Male", "Female"}
    assert set(out["age_group"]["groups"]) == {"<40", "65+"}
