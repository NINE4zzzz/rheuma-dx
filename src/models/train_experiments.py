"""Model experiments: 5 algorithms, Optuna tuning and imputation comparison.

Usage::

    python -m src.models.train_experiments

``OPTUNA_TRIALS`` and ``N_CV_FOLDS`` control the time budget.  Every model is
tuned with 5-fold stratified CV on the training split only; the validation
split is used once per model for the final comparison table.
"""
from __future__ import annotations

import os
import time

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

from src.data.preprocessing import get_feature_target, load_splits
from src.models.evaluation import (
    CLASS_ORDER,
    compute_metrics,
    encode_target,
    latency_stats,
    plot_model_comparison,
    update_metrics,
)
from src.utils.io import ARTIFACTS_DIR, FIGURES_DIR, save_json
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

N_TRIALS = int(os.getenv("OPTUNA_TRIALS", "10"))
N_FOLDS = int(os.getenv("N_CV_FOLDS", "5"))


def _imputed(scale: bool = False) -> Pipeline:
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    return Pipeline(steps)


def build_estimator(name: str, params: dict) -> Pipeline:
    """Instantiate a named algorithm with a leakage-safe preprocessing step."""
    if name == "random_forest":
        return Pipeline(
            [
                ("prep", _imputed()),
                ("clf", RandomForestClassifier(random_state=42, n_jobs=-1, **params)),
            ]
        )
    if name == "lightgbm":
        return Pipeline(
            [
                ("prep", "passthrough"),
                ("clf", LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1, **params)),
            ]
        )
    if name == "xgboost":
        return Pipeline(
            [
                ("prep", "passthrough"),
                (
                    "clf",
                    XGBClassifier(
                        random_state=42,
                        n_jobs=-1,
                        tree_method="hist",
                        eval_metric="mlogloss",
                        **params,
                    ),
                ),
            ]
        )
    if name == "svm_rbf":
        return Pipeline(
            [("prep", _imputed(scale=True)), ("clf", SVC(probability=True, random_state=42, **params))]
        )
    if name == "mlp":
        return Pipeline(
            [
                ("prep", _imputed(scale=True)),
                ("clf", MLPClassifier(random_state=42, max_iter=600, early_stopping=True, **params)),
            ]
        )
    raise ValueError(f"Unknown model: {name}")


def suggest_params(trial: optuna.Trial, name: str) -> dict:
    """Search space per algorithm."""
    if name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700, step=100),
            "max_depth": trial.suggest_int("max_depth", 6, 30),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", 0.3, 0.5]),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", "balanced_subsample"]),
        }
    if name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 80),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "class_weight": trial.suggest_categorical("class_weight", ["balanced", None]),
        }
    if name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 600, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
        }
    if name == "svm_rbf":
        return {
            "C": trial.suggest_float("C", 0.1, 100.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-4, 1e-1, log=True),
            "class_weight": "balanced",
        }
    if name == "mlp":
        hidden = trial.suggest_categorical("hidden_layer_sizes", ["64", "128", "128-64", "256-128"])
        return {
            "hidden_layer_sizes": tuple(int(v) for v in hidden.split("-")),
            "alpha": trial.suggest_float("alpha", 1e-5, 1e-2, log=True),
            "learning_rate_init": trial.suggest_float("learning_rate_init", 1e-4, 1e-2, log=True),
        }
    raise ValueError(name)


def tune_model(name: str, X: pd.DataFrame, y: np.ndarray, cv: StratifiedKFold) -> tuple[dict, float]:
    """Run Optuna for one algorithm; return best params and CV macro-F1."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, name)
        estimator = build_estimator(name, params)
        scores = cross_val_score(estimator, X, y, cv=cv, scoring="f1_macro", n_jobs=1)
        return float(scores.mean())

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
    best_params = suggest_params(optuna.trial.FixedTrial(study.best_params), name)
    logger.info("%s | best CV macro-F1=%.4f | params=%s", name, study.best_value, best_params)
    return best_params, float(study.best_value)


def oof_metrics(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, cv: StratifiedKFold) -> dict:
    """Out-of-fold predictions -> metrics (macro-F1, recall, FPR, AUC)."""
    estimator = build_estimator(name, params)
    proba = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=1)
    pred = proba.argmax(axis=1)
    return compute_metrics(y, pred, proba)


def compare_imputation(X: pd.DataFrame, y: np.ndarray, cv: StratifiedKFold, params: dict) -> dict:
    """Compare native NaN handling vs median vs most-frequent imputation for LightGBM."""
    results = {}
    for strategy in ("native", "median", "most_frequent"):
        if strategy == "native":
            estimator = build_estimator("lightgbm", params)
        else:
            estimator = Pipeline(
                [
                    ("prep", SimpleImputer(strategy=strategy)),
                    (
                        "clf",
                        LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1, **params),
                    ),
                ]
            )
        proba = cross_val_predict(estimator, X, y, cv=cv, method="predict_proba", n_jobs=1)
        metrics = compute_metrics(y, proba.argmax(axis=1), proba)
        results[strategy] = {
            "macro_f1": metrics["macro_f1"],
            "macro_recall": metrics["macro_recall"],
            "macro_fpr_ovr": metrics["macro_fpr_ovr"],
        }
        logger.info(
            "imputation=%s | macro-F1=%.4f recall=%.4f FPR=%.4f",
            strategy,
            metrics["macro_f1"],
            metrics["macro_recall"],
            metrics["macro_fpr_ovr"],
        )
    return results


def main() -> None:
    """Run tuning for all algorithms and persist a comparison table."""
    set_seed()
    train, val, _ = load_splits()
    X_train, y_train = get_feature_target(train)
    X_val, y_val = get_feature_target(val)
    y_train_enc, y_val_enc = encode_target(y_train), encode_target(y_val)
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)

    model_names = ["random_forest", "lightgbm", "xgboost", "svm_rbf", "mlp"]
    rows, best_params_all, per_model_metrics = [], {}, {}
    for name in model_names:
        start = time.perf_counter()
        params, cv_score = tune_model(name, X_train, y_train_enc, cv)
        oof = oof_metrics(name, params, X_train, y_train_enc, cv)
        estimator = build_estimator(name, params).fit(X_train, y_train_enc)
        val_proba = estimator.predict_proba(X_val)
        val_metrics = compute_metrics(y_val_enc, val_proba.argmax(axis=1), val_proba)
        latency = latency_stats(lambda: estimator.predict_proba(X_val.iloc[[0]]), n_runs=50, warmup=5)
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "model": name,
                "cv_macro_f1": cv_score,
                "oof_macro_f1": oof["macro_f1"],
                "oof_macro_recall": oof["macro_recall"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_macro_recall": val_metrics["macro_recall"],
                "val_macro_fpr": val_metrics["macro_fpr_ovr"],
                "val_roc_auc": val_metrics["roc_auc_ovr_macro"],
                "val_pr_auc": val_metrics["pr_auc_macro"],
                "latency_p95_ms": latency["p95_ms"],
                "tuning_seconds": round(elapsed, 1),
                "best_params": params,
            }
        )
        best_params_all[name] = params
        per_model_metrics[name] = {"oof": oof, "val": val_metrics, "latency": latency}
        logger.info(
            "%s | val macro-F1=%.4f recall=%.4f FPR=%.4f | %.0fs",
            name,
            val_metrics["macro_f1"],
            val_metrics["macro_recall"],
            val_metrics["macro_fpr_ovr"],
            elapsed,
        )

    results = pd.DataFrame(rows).sort_values("val_macro_f1", ascending=False)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results.drop(columns=["best_params"]).to_csv(
        ARTIFACTS_DIR / "experiments_results.csv", index=False, encoding="utf-8"
    )
    save_json(best_params_all, ARTIFACTS_DIR / "best_params.json")
    plot_model_comparison(
        results,
        FIGURES_DIR / "model_comparison.png",
        f1_col="val_macro_f1",
        recall_col="val_macro_recall",
    )

    imputation = compare_imputation(X_train, y_train_enc, cv, best_params_all["lightgbm"])
    save_json(imputation, ARTIFACTS_DIR / "imputation_comparison.json")
    update_metrics(
        "experiments",
        {
            "n_trials": N_TRIALS,
            "n_folds": N_FOLDS,
            "results": results.drop(columns=["best_params"]).to_dict(orient="records"),
            "best_params": best_params_all,
            "per_model": per_model_metrics,
            "imputation_comparison": imputation,
        },
    )
    logger.info("Experiments finished. Best model: %s", results.iloc[0]["model"])


if __name__ == "__main__":
    main()
