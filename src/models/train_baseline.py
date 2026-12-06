"""Baseline model: logistic regression with median imputation.

Usage::

    python -m src.models.train_baseline

The baseline is the *champion* in the A/B plan; experiments in
``train_experiments.py`` compete with it as challengers.
"""
from __future__ import annotations

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import (
    BINARY_FEATURES,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    get_feature_target,
    load_splits,
)
from src.models.evaluation import (
    CLASS_ORDER,
    compute_metrics,
    encode_target,
    plot_confusion_matrix,
    update_metrics,
)
from src.utils.io import ARTIFACTS_DIR, FIGURES_DIR
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)


def build_preprocessor() -> ColumnTransformer:
    """Median/most-frequent imputation + scaling; no leakage (fit on train only)."""
    numeric = Pipeline(
        [("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]
    )
    binary = Pipeline([("imputer", SimpleImputer(strategy="most_frequent"))])
    age_group = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    return ColumnTransformer(
        [
            ("num", numeric, NUMERIC_FEATURES),
            ("bin", binary, BINARY_FEATURES),
            ("age_group", age_group, ["age_group"]),
        ],
        remainder="drop",
    )


def build_baseline() -> Pipeline:
    """Full baseline pipeline (preprocessing + balanced logistic regression)."""
    return Pipeline(
        [
            ("prep", build_preprocessor()),
            (
                "clf",
                LogisticRegression(
                    max_iter=3000,
                    class_weight="balanced",
                    solver="lbfgs",
                    random_state=42,
                ),
            ),
        ]
    )


def main() -> None:
    """Train the baseline, evaluate on val/test and persist artefacts."""
    set_seed()
    train, val, test = load_splits()
    X_train, y_train = get_feature_target(train)
    X_val, y_val = get_feature_target(val)
    X_test, y_test = get_feature_target(test)
    y_train_enc, y_val_enc, y_test_enc = map(encode_target, (y_train, y_val, y_test))

    model = build_baseline()
    model.fit(X_train, y_train_enc)
    logger.info("Baseline trained on %d samples", len(X_train))

    results = {}
    for split_name, X, y in (("val", X_val, y_val_enc), ("test", X_test, y_test_enc)):
        proba = model.predict_proba(X)
        pred = proba.argmax(axis=1)
        metrics = compute_metrics(y, pred, proba)
        results[split_name] = metrics
        logger.info(
            "%s | macro-F1=%.4f macro-recall=%.4f macro-FPR=%.4f acc=%.4f",
            split_name,
            metrics["macro_f1"],
            metrics["macro_recall"],
            metrics["macro_fpr_ovr"],
            metrics["accuracy"],
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_confusion_matrix(
        results["test"]["confusion_matrix"],
        CLASS_ORDER,
        FIGURES_DIR / "baseline_confusion_matrix.png",
        title="Baseline (LogReg) - test split",
    )
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, ARTIFACTS_DIR / "baseline_logreg.joblib")
    update_metrics(
        "baseline_logreg",
        {
            "model": "LogisticRegression(class_weight=balanced)",
            "imputation": "median (numeric), most_frequent (binary)",
            "val": results["val"],
            "test": results["test"],
        },
    )
    logger.info("Baseline metrics written to artifacts/metrics.json")


if __name__ == "__main__":
    main()
