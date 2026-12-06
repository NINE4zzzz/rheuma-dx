"""Tests for baseline helpers and hypothesis-comparison logic."""
from __future__ import annotations

import numpy as np

from src.data.preprocessing import MODEL_FEATURES, get_feature_target, prepare_dataset
from src.models.hypotheses import _compare
from src.models.train_baseline import build_baseline, build_preprocessor


def test_preprocessor_output_shape(raw_frame) -> None:
    prepared, _ = prepare_dataset(raw_frame)
    X, _ = get_feature_target(prepared)
    transformed = build_preprocessor().fit_transform(X)
    assert transformed.shape == (len(X), len(MODEL_FEATURES))


def test_baseline_fits_and_predicts(raw_frame) -> None:
    from src.models.evaluation import encode_target

    prepared, _ = prepare_dataset(raw_frame)
    X, y = get_feature_target(prepared)
    model = build_baseline().fit(X, encode_target(y))
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 7)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_compare_marks_hypothesis_not_rejected() -> None:
    baseline = np.array([0.70, 0.71, 0.69, 0.72, 0.70, 0.71, 0.70, 0.72, 0.69, 0.71])
    variant = baseline + 0.08
    result = _compare("H", "statement", "macro_f1", baseline, variant, min_effect=0.05)
    assert result["criterion_met"] is True
    assert result["conclusion"] == "not_rejected"


def test_compare_marks_hypothesis_rejected_for_small_effect() -> None:
    baseline = np.array([0.70, 0.71, 0.69, 0.72, 0.70, 0.71, 0.70, 0.72, 0.69, 0.71])
    variant = baseline + 0.01
    result = _compare("H", "statement", "macro_f1", baseline, variant, min_effect=0.05)
    assert result["criterion_met"] is False
    assert result["conclusion"] == "rejected"
