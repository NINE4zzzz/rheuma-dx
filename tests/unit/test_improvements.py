"""Tests for the v1.1 improvements (group thresholds, conformal, bootstrap, DCA)."""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import CLASS_ORDER
from src.models.evaluation import compute_metrics
from src.models.improve_final import (
    bootstrap_recall_ci,
    conformal_quantile,
    conformal_report,
    conformal_sets,
    decision_curve,
    tune_sex_thresholds,
)
from src.models.predict import ModelService, sha256_file
from src.models.thresholding import apply_group_thresholds, apply_thresholds


def test_group_thresholds_without_overrides_equal_argmax_rule() -> None:
    rng = np.random.RandomState(0)
    proba = rng.dirichlet(np.ones(7), size=40)
    thresholds = {c: 1.01 for c in CLASS_ORDER}
    np.testing.assert_array_equal(
        apply_group_thresholds(proba, thresholds, None, ["Male"] * 40),
        apply_thresholds(proba, thresholds),
    )


def test_group_thresholds_override_changes_prediction() -> None:
    proba = np.zeros((2, 7))
    proba[0, 0] = 0.6  # Male row: class 0 dominant
    proba[1, 0] = 0.6  # Female row
    proba[0, 1] = 0.4
    proba[1, 1] = 0.4
    thresholds = {c: 1.01 for c in CLASS_ORDER}
    overrides = {"Male": {"ankylosing_spondylitis": 0.3}}
    pred = apply_group_thresholds(proba, thresholds, overrides, ["Male", "Female"])
    assert CLASS_ORDER[pred[0]] == "ankylosing_spondylitis"
    assert CLASS_ORDER[pred[1]] == "rheumatoid_arthritis"


def test_conformal_quantile_and_sets() -> None:
    proba = np.array([[0.8, 0.1, 0.0, 0.0, 0.05, 0.0, 0.05]] * 20)
    y = np.zeros(20, dtype=int)
    q = conformal_quantile(proba, y, alpha=0.1)
    assert 0.0 <= q <= 1.0
    sets = conformal_sets(proba, q=0.5)
    assert sets[:, 0].all()
    report = conformal_report(proba, y, q)
    assert report["empirical_coverage"] == 1.0
    assert report["avg_set_size"] >= 1


def test_bootstrap_recall_ci_perfect_predictions() -> None:
    y = np.repeat(np.arange(7), 30)
    out = bootstrap_recall_ci(y, y.copy(), n_boot=50)
    assert set(out) == set(CLASS_ORDER)
    for payload in out.values():
        assert payload["recall"] == 1.0
        assert payload["ci_low"] == payload["ci_high"] == 1.0


def test_decision_curve_net_benefit() -> None:
    y = np.array([0, 1] * 100)
    proba = y.astype(float)  # perfect model
    curve = decision_curve(y, proba, np.array([0.1, 0.3, 0.5]))
    assert np.allclose(curve["model"], 0.5)
    assert (curve["model"] >= curve["treat_all"] - 1e-9).all()


def test_tune_sex_thresholds_structure() -> None:
    rng = np.random.RandomState(0)
    y = np.repeat(np.arange(7), 20)
    proba = rng.dirichlet(np.ones(7), size=len(y))
    proba[np.arange(len(y)), y] += 0.6
    proba /= proba.sum(axis=1, keepdims=True)
    groups = ["Male", "Female"] * (len(y) // 2)
    result = tune_sex_thresholds(y, proba, {c: 1.01 for c in CLASS_ORDER}, groups)
    assert "adopted" in result
    assert "max_eo" in result and "baseline_max_eo" in result
    assert result["max_eo"] <= result["baseline_max_eo"]


def test_compute_metrics_top3(toy_model_service) -> None:
    y = np.array([0, 1, 2, 3, 4, 5, 6])
    proba = np.full((7, 7), 0.01)
    for row in range(7):
        proba[row, row] = 0.5
        proba[row, (row + 1) % 7] = 0.4
    pred = proba.argmax(axis=1)
    m = compute_metrics(y, pred, proba)
    assert m["macro_top3_recall"] == 1.0
    assert m["per_class"][CLASS_ORDER[0]]["top3_recall"] == 1.0


def test_model_service_with_conformal_and_group_thresholds(toy_model_service, toy_patient, tmp_path) -> None:
    bundle = dict(toy_model_service.bundle)
    bundle["conformal"] = {"alpha": 0.1, "q": 0.5}
    bundle["group_thresholds"] = {"Male": {"ankylosing_spondylitis": 0.05}}
    path = tmp_path / "toy_model_v11.joblib"
    joblib.dump(bundle, path)
    path.with_suffix(".sha256").write_text(sha256_file(path), encoding="utf-8")
    service = ModelService(path)
    result = service.predict_patient(toy_patient)
    assert "prediction_set" in result
    assert result["conformal_alpha"] == 0.1
    assert 1 <= len(result["prediction_set"]) <= 7
