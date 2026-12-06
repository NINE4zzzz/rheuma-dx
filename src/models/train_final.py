"""Final model: XGBoost with native missing handling, calibration, tuned
thresholds, SHAP explanations, fairness audit and deployment artefacts.

Usage::

    python -m src.models.train_final

Outputs
-------
* ``artifacts/model.joblib`` + ``artifacts/model.sha256``
* ``artifacts/metrics.json`` (key ``final_model``)
* ``artifacts/shap/*`` and ``artifacts/figures/*``
* ``artifacts/test_predictions.csv``
"""
from __future__ import annotations

import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from scipy.optimize import minimize_scalar
from sklearn.metrics import (
    log_loss,
    precision_recall_curve,
    roc_curve,
)
from sklearn.preprocessing import label_binarize
from xgboost import XGBClassifier

from src.data.preprocessing import (
    CLASS_DISPLAY,
    CLASS_ORDER,
    MODEL_FEATURES,
    get_feature_target,
    load_splits,
)
from src.models.evaluation import (
    compute_metrics,
    encode_target,
    equalized_odds,
    latency_stats,
    plot_confusion_matrix,
    update_metrics,
)
from src.models.predict import ModelService, sha256_file, urgency_reason
from src.models.thresholding import apply_thresholds, tune_thresholds
from src.utils.io import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    METRICS_PATH,
    MODEL_PATH,
    RAW_EXCEL,
    SHAP_DIR,
    load_json,
    save_json,
)
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
MODEL_VERSION = "1.0.0"
DEFAULT_PARAMS = {
    "n_estimators": 500,
    "learning_rate": 0.05,
    "max_depth": 6,
    "min_child_weight": 1,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------
def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Temperature-scale a probability matrix."""
    if temperature == 1.0:
        return proba
    logits = np.log(np.clip(proba, 1e-12, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    """Find T > 0 minimising validation log-loss."""

    def nll(log_t: float) -> float:
        return float(log_loss(y, apply_temperature(proba, float(np.exp(log_t))), labels=list(range(7))))

    result = minimize_scalar(nll, bounds=(np.log(0.5), np.log(5.0)), method="bounded")
    return float(np.exp(result.x))


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    """Top-label expected calibration error."""
    confidence = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y).astype(float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (confidence > low) & (confidence <= high)
        if mask.sum():
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def multiclass_brier(y: np.ndarray, proba: np.ndarray) -> float:
    onehot = label_binarize(y, classes=list(range(proba.shape[1])))
    return float(np.mean(np.sum((proba - onehot) ** 2, axis=1)))


# ---------------------------------------------------------------------------
# SHAP helpers
# ---------------------------------------------------------------------------
def shap_matrix(explainer: shap.TreeExplainer, X: pd.DataFrame) -> np.ndarray:
    """Normalise SHAP output to ``(n_samples, n_features, n_classes)``."""
    values = explainer.shap_values(X)
    if isinstance(values, list):
        arr = np.stack(values, axis=-1)
    else:
        arr = np.asarray(values)
        if arr.ndim == 2:
            arr = arr[..., None]
    if arr.ndim != 3:
        raise ValueError(f"Unexpected SHAP shape {arr.shape}")
    n, f = len(X), X.shape[1]
    if arr.shape[:2] != (n, f):
        if arr.shape[1] == n and arr.shape[2] == f:  # (classes, n, features)
            arr = np.transpose(arr, (1, 2, 0))
        elif arr.shape[0] == f and arr.shape[1] == n:  # (features, n, classes)
            arr = np.transpose(arr, (1, 0, 2))
    if arr.shape[:2] != (n, f):
        raise ValueError(f"Unexpected SHAP shape {arr.shape} for X={X.shape}")
    return arr


def plot_shap_global(shap_arr: np.ndarray, X: pd.DataFrame) -> list[dict]:
    """Bar plot of mean |SHAP| per feature and per-class beeswarm plots."""
    importance = np.abs(shap_arr).mean(axis=(0, 2))
    order = np.argsort(importance)[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(
        [X.columns[i] for i in order][::-1],
        importance[order][::-1],
        color="#2f6f9f",
    )
    ax.set_xlabel("mean |SHAP value| (all classes)")
    ax.set_title("Global feature importance")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "shap_global_importance.png", dpi=160)
    plt.close(fig)

    for c, name in enumerate(CLASS_ORDER):
        plt.figure(figsize=(9, 6))
        shap.summary_plot(shap_arr[:, :, c], X, show=False, max_display=15)
        plt.title(f"SHAP summary - {CLASS_DISPLAY[name]}", fontsize=11)
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"beeswarm_{name}.png", dpi=140)
        plt.close()

    top_features = []
    for i in order[:10]:
        top_features.append(
            {
                "feature": X.columns[i],
                "mean_abs_shap": round(float(importance[i]), 4),
                "per_class": {
                    CLASS_ORDER[c]: round(float(np.abs(shap_arr[:, i, c]).mean()), 4)
                    for c in range(len(CLASS_ORDER))
                },
            }
        )
    return top_features


def plot_shap_dependence(shap_arr: np.ndarray, X: pd.DataFrame, top_features: list[dict]) -> None:
    """Dependence plots for the 3 most important features (class with max impact)."""
    for item in top_features[:3]:
        feature = item["feature"]
        idx = list(X.columns).index(feature)
        best_class = int(np.argmax([item["per_class"][c] for c in CLASS_ORDER]))
        plt.figure(figsize=(8, 5))
        shap.dependence_plot(idx, shap_arr[:, :, best_class], X, show=False)
        plt.title(f"SHAP dependence - {feature} ({CLASS_DISPLAY[CLASS_ORDER[best_class]]})", fontsize=10)
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"dependence_{feature}.png", dpi=140)
        plt.close()


def plot_local_examples(shap_arr: np.ndarray, X: pd.DataFrame, pred: np.ndarray) -> None:
    """One local explanation per true class (top-8 contributions)."""
    for c, name in enumerate(CLASS_ORDER):
        rows = np.where((pred == c))[0]
        if len(rows) == 0:
            continue
        i = int(rows[0])
        values = shap_arr[i, :, c]
        order = np.argsort(np.abs(values))[::-1][:8]
        fig, ax = plt.subplots(figsize=(8, 4.5))
        colors = ["#c0392b" if values[j] >= 0 else "#2f6f9f" for j in order][::-1]
        ax.barh([X.columns[j] for j in order][::-1], values[order][::-1], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"Local explanation - predicted {CLASS_DISPLAY[name]} (patient row {i})")
        ax.set_xlabel("SHAP value (contribution to predicted class)")
        fig.tight_layout()
        fig.savefig(SHAP_DIR / f"local_{name}.png", dpi=140)
        plt.close(fig)


# ---------------------------------------------------------------------------
# Curves and fairness
# ---------------------------------------------------------------------------
def plot_roc_pr(y: np.ndarray, proba: np.ndarray) -> None:
    """Per-class ROC and precision-recall curves."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for c, name in enumerate(CLASS_ORDER):
        binary = y == c
        fpr, tpr, _ = roc_curve(binary, proba[:, c])
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={np.trapezoid(tpr, fpr):.3f})")
        precision, recall, _ = precision_recall_curve(binary, proba[:, c])
        axes[1].plot(recall, precision, label=f"{name}")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=0.8)
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate")
    axes[0].set_title("ROC curves (one-vs-rest)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("Precision-recall curves")
    for ax in axes:
        ax.legend(fontsize=6.5, loc="lower right" if ax is axes[1] else "best")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "roc_pr_curves.png", dpi=160)
    plt.close(fig)


def plot_reliability(y: np.ndarray, before: np.ndarray, after: np.ndarray) -> dict:
    """Reliability diagram of top-1 confidence before/after temperature scaling."""
    fig, ax = plt.subplots(figsize=(6, 5))
    out = {}
    for label, proba, color in (("before", before, "#888888"), ("after", after, "#2f6f9f")):
        confidence = proba.max(axis=1)
        correct = (proba.argmax(axis=1) == y).astype(float)
        bins = np.linspace(0, 1, 11)
        xs, ys = [], []
        for low, high in zip(bins[:-1], bins[1:]):
            mask = (confidence > low) & (confidence <= high)
            if mask.sum():
                xs.append(confidence[mask].mean())
                ys.append(correct[mask].mean())
        ax.plot(xs, ys, marker="o", label=label, color=color)
        out[f"ece_{label}"] = expected_calibration_error(y, proba)
        out[f"brier_{label}"] = multiclass_brier(y, proba)
    ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
    ax.set_xlabel("Mean predicted confidence")
    ax.set_ylabel("Empirical accuracy")
    ax.set_title("Reliability diagram (top-1)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "calibration_curve.png", dpi=160)
    plt.close(fig)
    return out


def fairness_audit(test: pd.DataFrame, y: np.ndarray, pred: np.ndarray) -> dict:
    """Equalized-odds differences by sex and age band."""
    age_band = pd.cut(test["age"], bins=[17, 39, 64, 120], labels=["<40", "40-64", "65+"]).astype(str)
    return {
        "sex": equalized_odds(y, pred, test["gender"].reset_index(drop=True)),
        "age_group": equalized_odds(y, pred, age_band.reset_index(drop=True)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    """Train, calibrate, threshold, explain and persist the final model."""
    set_seed()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SHAP_DIR.mkdir(parents=True, exist_ok=True)

    train, val, test = load_splits()
    X_train, y_train = get_feature_target(train)
    X_val, y_val = get_feature_target(val)
    X_test, y_test = get_feature_target(test)
    y_train, y_val, y_test = encode_target(y_train), encode_target(y_val), encode_target(y_test)

    params = DEFAULT_PARAMS
    if (ARTIFACTS_DIR / "best_params.json").exists():
        stored = load_json(ARTIFACTS_DIR / "best_params.json")
        if "xgboost" in stored:
            params = {**DEFAULT_PARAMS, **stored["xgboost"]}
            logger.info("Using tuned XGBoost parameters: %s", params)

    model = XGBClassifier(
        random_state=42,
        n_jobs=-1,
        tree_method="hist",
        eval_metric="mlogloss",
        **params,
    )
    model.fit(X_train, y_train)
    logger.info("Final XGBoost fitted on %d rows", len(X_train))

    proba_val_raw = model.predict_proba(X_val)
    temperature = fit_temperature(proba_val_raw, y_val)
    proba_val = apply_temperature(proba_val_raw, temperature)
    logger.info("Fitted temperature T=%.3f", temperature)

    val_argmax = compute_metrics(y_val, proba_val.argmax(axis=1), proba_val)
    tuning = tune_thresholds(y_val, proba_val, max_fpr=0.20, min_recall_floor=0.70)
    thresholds = tuning["thresholds"]
    pred_val = apply_thresholds(proba_val, thresholds)
    val_tuned = compute_metrics(y_val, pred_val, proba_val)
    logger.info(
        "val argmax macro-F1=%.4f -> tuned macro-F1=%.4f recall=%.4f FPR=%.4f",
        val_argmax["macro_f1"],
        val_tuned["macro_f1"],
        val_tuned["macro_recall"],
        val_tuned["macro_fpr_ovr"],
    )

    proba_test_raw = model.predict_proba(X_test)
    proba_test = apply_temperature(proba_test_raw, temperature)
    test_argmax = compute_metrics(y_test, proba_test.argmax(axis=1), proba_test)
    pred_test = apply_thresholds(proba_test, thresholds)
    test_tuned = compute_metrics(y_test, pred_test, proba_test)
    logger.info(
        "test argmax macro-F1=%.4f -> tuned macro-F1=%.4f recall=%.4f FPR=%.4f",
        test_argmax["macro_f1"],
        test_tuned["macro_f1"],
        test_tuned["macro_recall"],
        test_tuned["macro_fpr_ovr"],
    )

    # -- explanations -----------------------------------------------------
    explainer = shap.TreeExplainer(model)
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_test), size=min(1000, len(X_test)), replace=False)
    shap_sample = X_test.iloc[sample_idx].reset_index(drop=True)
    shap_arr = shap_matrix(explainer, shap_sample)
    top_features = plot_shap_global(shap_arr, shap_sample)
    plot_shap_dependence(shap_arr, shap_sample, top_features)
    plot_local_examples(shap_arr, shap_sample, pred_test[sample_idx])
    logger.info("SHAP artefacts written to %s", SHAP_DIR)

    # -- curves -----------------------------------------------------------
    plot_roc_pr(y_test, proba_test)
    calibration = plot_reliability(y_test, proba_test_raw, proba_test)
    plot_confusion_matrix(
        test_tuned["confusion_matrix"],
        CLASS_ORDER,
        FIGURES_DIR / "final_confusion_matrix.png",
        title="Final model (tuned thresholds) - test split",
    )

    # -- fairness ---------------------------------------------------------
    fairness = fairness_audit(test, y_test, pred_test)

    # -- error analysis ---------------------------------------------------
    test_out = test[["patient_id", "age", "gender", "disease"]].copy()
    test_out["true_class"] = [CLASS_ORDER[i] for i in y_test]
    test_out["predicted_class"] = [CLASS_ORDER[i] for i in pred_test]
    test_out["confidence"] = proba_test.max(axis=1)
    test_out["urgent"] = [
        urgency_reason(CLASS_ORDER[pred_test[i]], proba_test[i], CLASS_ORDER)[0]
        for i in range(len(test_out))
    ]
    test_out.to_csv(ARTIFACTS_DIR / "test_predictions.csv", index=False, encoding="utf-8")
    errors = test_out[test_out["true_class"] != test_out["predicted_class"]]
    top_confusions = (
        errors.groupby(["true_class", "predicted_class"]).size().sort_values(ascending=False).head(10)
    )
    error_examples = errors.groupby("true_class").head(2)
    error_examples.to_csv(ARTIFACTS_DIR / "error_examples.csv", index=False, encoding="utf-8")

    # -- persistence ------------------------------------------------------
    metadata = {
        "version": MODEL_VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": sha256_file(RAW_EXCEL),
        "random_seed": 42,
        "algorithm": "XGBoost (XGBClassifier)",
        "hyperparameters": params,
        "temperature": temperature,
        "feature_names": MODEL_FEATURES,
        "n_train": int(len(X_train)),
        "n_val": int(len(X_val)),
        "n_test": int(len(X_test)),
        "library_versions": {
            "python": platform.python_version(),
            "xgboost": xgboost.__version__,
            "scikit-learn": sklearn.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "shap": shap.__version__,
        },
        "metrics": {
            "val_argmax_macro_f1": val_argmax["macro_f1"],
            "val_tuned_macro_f1": val_tuned["macro_f1"],
            "test_argmax_macro_f1": test_argmax["macro_f1"],
            "test_tuned_macro_f1": test_tuned["macro_f1"],
            "test_tuned_macro_recall": test_tuned["macro_recall"],
        },
    }
    bundle = {
        "model": model,
        "feature_names": MODEL_FEATURES,
        "class_order": CLASS_ORDER,
        "thresholds": thresholds,
        "temperature": temperature,
        "metadata": metadata,
    }
    joblib.dump(bundle, MODEL_PATH)
    digest = sha256_file(MODEL_PATH)
    MODEL_PATH.with_suffix(".sha256").write_text(digest, encoding="utf-8")
    logger.info("Saved %s (sha256=%s...)", MODEL_PATH, digest[:16])

    # -- deployment sanity + latency --------------------------------------
    service = ModelService(MODEL_PATH)
    sample = X_test.iloc[[0]]
    latency = latency_stats(lambda: service.predict_frame(sample, explain=True), n_runs=100, warmup=5)
    logger.info("Inference latency p95=%.2f ms", latency["p95_ms"])

    # -- business targets -------------------------------------------------
    per_class_recall = {c: test_tuned["per_class"][c]["recall"] for c in CLASS_ORDER}
    business = {
        "macro_recall_ge_0_80": test_tuned["macro_recall"] >= 0.80,
        "macro_recall": test_tuned["macro_recall"],
        "per_class_recall_ge_0_75": all(v >= 0.75 for v in per_class_recall.values()),
        "per_class_recall_ge_0_70": all(v >= 0.70 for v in per_class_recall.values()),
        "per_class_recall": per_class_recall,
        "control_fpr_lt_0_20": (test_tuned["control_fpr"] or 0) < 0.20,
        "control_fpr": test_tuned["control_fpr"],
        "macro_fpr_lt_0_20": test_tuned["macro_fpr_ovr"] < 0.20,
        "p95_latency_lt_300ms": latency["p95_ms"] < 300,
        "equalized_odds_sex_le_0_10": fairness["sex"]["max_equalized_odds_diff"] <= 0.10,
        "equalized_odds_age_le_0_10": fairness["age_group"]["max_equalized_odds_diff"] <= 0.10,
    }

    final_payload = {
        "model": "XGBoost",
        "params": params,
        "temperature": temperature,
        "thresholds": thresholds,
        "threshold_tuning": tuning,
        "argmax": {"val": val_argmax, "test": test_argmax},
        "thresholded": {"val": val_tuned, "test": test_tuned},
        "calibration": calibration,
        "fairness": fairness,
        "latency": latency,
        "business_targets": business,
        "shap_global_top_features": top_features,
        "top_confusions": [
            {"true": t, "predicted": p, "count": int(c)} for (t, p), c in top_confusions.items()
        ],
        "artifact": {"path": str(MODEL_PATH), "sha256": digest},
    }
    update_metrics("final_model", final_payload)
    save_json(final_payload, ARTIFACTS_DIR / "final_metrics.json")
    logger.info("Final metrics written to %s and %s", METRICS_PATH, ARTIFACTS_DIR / "final_metrics.json")


if __name__ == "__main__":
    main()
