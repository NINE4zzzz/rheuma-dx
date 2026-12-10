"""Tests for the rare-class experiment helpers."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.rare_experiment import domain_features, ensemble_proba, label_metrics, recommend


def test_domain_features_adds_interactions_without_mutating_input() -> None:
    frame = pd.DataFrame(
        [
            {
                "hla_b27": 1.0,
                "age": 40.0,
                "crp": 10.0,
                "esr": 20.0,
                "autoantibody_burden": 2.0,
                "gender_male": 1.0,
                "rf": 30.0,
                "anti_ccp": 20.0,
            }
        ]
    )
    original = frame.copy()
    out = domain_features(frame)
    expected = {"hla_b27_x_age", "crp_x_esr", "antibody_x_male", "rf_x_ccp", "age_x_crp"}
    assert expected <= set(out.columns)
    assert out["hla_b27_x_age"].iloc[0] == 40.0
    assert out["crp_x_esr"].iloc[0] == 200.0
    pd.testing.assert_frame_equal(frame, original)


def test_label_metrics_perfect_predictions() -> None:
    y = np.arange(7)
    proba = np.eye(7)
    result = label_metrics(y, y, proba)
    assert result["macro_recall"] == 1.0
    assert result["top3_hit_rate"] == 1.0
    assert result["as_recall"] == 1.0
    assert result["rea_precision"] == 1.0


def test_ensemble_proba_is_normalised() -> None:
    first = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3]])
    second = np.array([[0.5, 0.3, 0.2], [0.1, 0.6, 0.3]])
    out = ensemble_proba([first, second], [0.6, 0.4])
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
    np.testing.assert_allclose(out[0], 0.6 * first[0] + 0.4 * second[0])


def _results() -> dict:
    return {
        "current_model": {
            "val": {"macro_recall": 0.80, "as_recall": 0.70, "rea_precision": 0.60},
            "test": {"macro_recall": 0.80, "as_recall": 0.70, "rea_precision": 0.60},
        },
        "candidates": {
            "bad_rare": {
                "val": {"macro_recall": 0.83, "as_recall": 0.68, "rea_precision": 0.50},
                "test": {"macro_recall": 0.83, "as_recall": 0.68, "rea_precision": 0.50},
            },
            "great": {
                "val": {"macro_recall": 0.82, "as_recall": 0.72, "rea_precision": 0.62},
                "test": {"macro_recall": 0.81, "as_recall": 0.71, "rea_precision": 0.61},
            },
        },
    }


def test_recommend_rejects_macro_winner_that_hurts_rare_classes() -> None:
    result = recommend(_results())
    assert result["candidate"] == "bad_rare"
    assert result["adopt"] is False


def test_recommend_accepts_balanced_improvement() -> None:
    results = _results()
    results["candidates"] = {"great": results["candidates"]["great"]}
    result = recommend(results)
    assert result["candidate"] == "great"
    assert result["adopt"] is True
