"""Tests for experiment helpers (estimators, search spaces, OOF metrics)."""
from __future__ import annotations

import optuna
import pytest
from sklearn.model_selection import StratifiedKFold

from src.models import train_experiments as te

FIXED = {
    "random_forest": {
        "n_estimators": 50, "max_depth": 5, "min_samples_leaf": 2,
        "max_features": "sqrt", "class_weight": "balanced",
    },
    "lightgbm": {
        "n_estimators": 30, "learning_rate": 0.1, "num_leaves": 15, "min_child_samples": 5,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_alpha": 0.1, "reg_lambda": 0.1,
        "class_weight": None,
    },
    "xgboost": {
        "n_estimators": 30, "learning_rate": 0.1, "max_depth": 4, "min_child_weight": 2,
        "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 0.1,
    },
    "svm_rbf": {"C": 1.0, "gamma": 0.01},
    "mlp": {"hidden_layer_sizes": "128-64", "alpha": 1e-4, "learning_rate_init": 1e-3},
}


@pytest.mark.parametrize("name", list(FIXED))
def test_suggest_params(name: str) -> None:
    params = te.suggest_params(optuna.trial.FixedTrial(FIXED[name]), name)
    assert isinstance(params, dict) and params
    if name == "mlp":
        assert params["hidden_layer_sizes"] == (128, 64)


@pytest.mark.parametrize("name", list(FIXED))
def test_build_estimator(name: str) -> None:
    estimator = te.build_estimator(name, te.suggest_params(optuna.trial.FixedTrial(FIXED[name]), name))
    assert hasattr(estimator, "fit")
    assert hasattr(estimator, "predict_proba")


def test_unknown_model_raises() -> None:
    with pytest.raises(ValueError):
        te.build_estimator("nope", {})
    with pytest.raises(ValueError):
        te.suggest_params(optuna.trial.FixedTrial({}), "nope")


@pytest.fixture
def small_xy(prepared_frame):
    from src.data.preprocessing import CLASS_ORDER, get_feature_target

    X, y = get_feature_target(prepared_frame)
    encoded = y.map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy()
    return X, encoded


def test_tune_oof_and_imputation(small_xy, monkeypatch) -> None:
    monkeypatch.setattr(te, "N_TRIALS", 1)
    X, y = small_xy
    cv = StratifiedKFold(n_splits=2, shuffle=True, random_state=0)
    params, score = te.tune_model("lightgbm", X, y, cv)
    assert 0.0 <= score <= 1.0
    metrics = te.oof_metrics("lightgbm", params, X, y, cv)
    assert "macro_f1" in metrics
    comparison = te.compare_imputation(X, y, cv, params)
    assert set(comparison) == {"native", "median", "most_frequent"}
