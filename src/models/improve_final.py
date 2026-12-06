"""v1.1.0 improvements over the v1.0 final model.

Protocol (declared before running):
    1. Four model variants (base / sample weights / interactions / both) are
       compared on the **validation** split with constrained threshold tuning.
    2. The winner is selected by ``min_class_recall + 0.5 * macro_recall``
       among variants with macro-recall >= 0.80 and macro-FPR < 0.20.
    3. Temperature, thresholds, conformal quantile and optional sex-specific
       threshold overrides are fitted on validation.
    4. The **test** split is evaluated exactly once with the frozen choices.

Adds: top-3 recall, bootstrap confidence intervals, conformal prediction sets,
decision-curve analysis and equalized-odds post-processing.

Usage::

    python -m src.models.improve_final
"""
from __future__ import annotations

import platform
from datetime import datetime, timezone

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from src.data.preprocessing import (
    CLASS_DISPLAY,
    CLASS_ORDER,
    EXTENDED_FEATURES,
    MODEL_FEATURES,
    add_interaction_features,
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
from src.models.predict import ModelService, sha256_file
from src.models.thresholding import apply_group_thresholds, apply_thresholds, tune_thresholds
from src.models.train_final import (
    apply_temperature,
    fit_temperature,
    plot_local_examples,
    plot_reliability,
    plot_roc_pr,
    plot_shap_dependence,
    plot_shap_global,
    shap_matrix,
)
from src.utils.io import (
    ARTIFACTS_DIR,
    FIGURES_DIR,
    MODEL_PATH,
    RAW_EXCEL,
    SHAP_DIR,
    load_json,
    save_json,
)
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
VERSION = "1.1.0"
AS_IDX = CLASS_ORDER.index("ankylosing_spondylitis")
REA_IDX = CLASS_ORDER.index("reactive_arthritis")
SLE_IDX = CLASS_ORDER.index("systemic_lupus_erythematosus")

DEFAULT_PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.0221,
    "max_depth": 5,
    "min_child_weight": 5,
    "subsample": 0.914,
    "colsample_bytree": 0.60,
    "reg_lambda": 0.114,
}


# ---------------------------------------------------------------------------
# Model variants
# ---------------------------------------------------------------------------
def load_params() -> dict:
    path = ARTIFACTS_DIR / "best_params.json"
    if path.exists():
        return {**DEFAULT_PARAMS, **load_json(path).get("xgboost", {})}
    return dict(DEFAULT_PARAMS)


def variant_frame(X: pd.DataFrame, augment: bool) -> pd.DataFrame:
    """Return base features or the extended interaction block."""
    if augment:
        return add_interaction_features(X)[EXTENDED_FEATURES]
    return X[MODEL_FEATURES]


def make_weights(y: np.ndarray, boost_as: float, boost_rea: float) -> np.ndarray:
    weights = np.ones(len(y), dtype=float)
    weights[y == AS_IDX] *= boost_as
    weights[y == REA_IDX] *= boost_rea
    return weights


def fit_model(X: pd.DataFrame, y: np.ndarray, params: dict, weights: np.ndarray | None) -> XGBClassifier:
    model = XGBClassifier(
        random_state=42, n_jobs=-1, tree_method="hist", eval_metric="mlogloss", **params
    )
    model.fit(X, y, sample_weight=weights)
    return model


def evaluate_variant(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    params: dict,
    augment: bool,
    boost_as: float,
    boost_rea: float,
    floor: float = 0.75,
) -> dict:
    """Fit one variant and score it on validation with constrained thresholds."""
    model = fit_model(
        variant_frame(X_train, augment),
        y_train,
        params,
        make_weights(y_train, boost_as, boost_rea),
    )
    proba = model.predict_proba(variant_frame(X_val, augment))
    tuning = tune_thresholds(
        y_val, proba, max_fpr=0.20, min_recall_floor=floor, floor_weight=10.0
    )
    pred = apply_thresholds(proba, tuning["thresholds"])
    metrics = compute_metrics(y_val, pred, proba)
    return {
        "model": model,
        "proba": proba,
        "thresholds": tuning["thresholds"],
        "macro_f1": metrics["macro_f1"],
        "macro_recall": metrics["macro_recall"],
        "macro_fpr": metrics["macro_fpr_ovr"],
        "min_class_recall": min(v["recall"] for v in metrics["per_class"].values()),
        "as_recall": metrics["per_class"]["ankylosing_spondylitis"]["recall"],
        "rea_recall": metrics["per_class"]["reactive_arthritis"]["recall"],
        "macro_top3_recall": metrics["macro_top3_recall"],
    }


def select_variant(results: list[dict]) -> dict:
    """Declared selection rule: feasibility first, then worst class + mean."""
    feasible = [r for r in results if r["macro_recall"] >= 0.80 and r["macro_fpr"] < 0.20]
    pool = feasible or results
    winner = max(pool, key=lambda r: r["min_class_recall"] + 0.5 * r["macro_recall"])
    return winner


# ---------------------------------------------------------------------------
# Conformal prediction (LAC / least-ambiguous set-valued classifier)
# ---------------------------------------------------------------------------
def conformal_quantile(proba_cal: np.ndarray, y_cal: np.ndarray, alpha: float = 0.10) -> float:
    """Split-conformal quantile of the non-conformity scores ``1 - p(true)``."""
    scores = 1.0 - proba_cal[np.arange(len(y_cal)), y_cal]
    n = len(scores)
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, level, method="higher"))


def conformal_sets(proba: np.ndarray, q: float) -> np.ndarray:
    """Boolean matrix of classes included in each prediction set."""
    return proba >= (1.0 - q)


def conformal_report(proba: np.ndarray, y: np.ndarray, q: float) -> dict:
    sets = conformal_sets(proba, q)
    coverage = float(sets[np.arange(len(y)), y].mean())
    sizes = sets.sum(axis=1)
    per_class = {}
    for idx, name in enumerate(CLASS_ORDER):
        mask = y == idx
        per_class[name] = {
            "coverage": float(sets[mask, idx].mean()) if mask.any() else 0.0,
            "avg_set_size": float(sizes[mask].mean()) if mask.any() else 0.0,
        }
    return {
        "q": q,
        "target_coverage": None,
        "empirical_coverage": coverage,
        "avg_set_size": float(sizes.mean()),
        "median_set_size": float(np.median(sizes)),
        "per_class": per_class,
    }


# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------
def bootstrap_recall_ci(
    y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42
) -> dict:
    """Percentile 95% CI for per-class recall."""
    rng = np.random.RandomState(seed)
    out = {}
    for idx, name in enumerate(CLASS_ORDER):
        positives = np.where(y_true == idx)[0]
        if len(positives) == 0:
            continue
        correct = (y_pred[positives] == idx).astype(float)
        draws = np.array(
            [correct[rng.choice(len(correct), len(correct), replace=True)].mean() for _ in range(n_boot)]
        )
        out[name] = {
            "recall": float(correct.mean()),
            "ci_low": float(np.percentile(draws, 2.5)),
            "ci_high": float(np.percentile(draws, 97.5)),
            "n": int(len(positives)),
        }
    return out


def bootstrap_eo_ci(
    y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series, n_boot: int = 300, seed: int = 42
) -> dict:
    """Percentile 95% CI for the max equalized-odds difference."""
    rng = np.random.RandomState(seed)
    groups = pd.Series(groups).reset_index(drop=True)
    values = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, size=n)
        result = equalized_odds(y_true[idx], y_pred[idx], groups.iloc[idx].reset_index(drop=True))
        values.append(result["max_equalized_odds_diff"])
    values = np.asarray(values)
    return {
        "mean": float(values.mean()),
        "ci_low": float(np.percentile(values, 2.5)),
        "ci_high": float(np.percentile(values, 97.5)),
    }


# ---------------------------------------------------------------------------
# Fairness post-processing (threshold overrides by sex, selected on validation)
# ---------------------------------------------------------------------------
def tune_sex_thresholds(
    y_val: np.ndarray,
    proba_val: np.ndarray,
    base_thresholds: dict,
    group_values: list[str],
    target_class: str = "ankylosing_spondylitis",
    max_recall_drop: float = 0.01,
) -> dict:
    """Grid-search sex-specific thresholds for one class to minimise max EO on validation."""
    base_pred = apply_thresholds(proba_val, base_thresholds)
    base_metrics = compute_metrics(y_val, base_pred)
    base_recall = base_metrics["macro_recall"]
    base_eo = equalized_odds(y_val, base_pred, pd.Series(group_values))["max_equalized_odds_diff"]

    best = {
        "overrides": {},
        "max_eo": base_eo,
        "macro_recall": base_recall,
        "adopted": False,
    }
    grid = [round(x, 2) for x in np.arange(0.05, 0.85, 0.05)]
    for male_t in grid:
        for female_t in grid:
            overrides = {"Male": {target_class: male_t}, "Female": {target_class: female_t}}
            pred = apply_group_thresholds(proba_val, base_thresholds, overrides, group_values)
            cm = confusion_matrix(y_val, pred, labels=list(range(7)))
            support = np.bincount(y_val, minlength=7).clip(1)
            recall = float((np.diag(cm) / support).mean())
            if recall < base_recall - max_recall_drop:
                continue
            eo = equalized_odds(y_val, pred, pd.Series(group_values))["max_equalized_odds_diff"]
            if eo < best["max_eo"] - 1e-9:
                best = {
                    "overrides": overrides,
                    "max_eo": float(eo),
                    "macro_recall": recall,
                    "male_threshold": male_t,
                    "female_threshold": female_t,
                }
    best["baseline_max_eo"] = float(base_eo)
    best["baseline_macro_recall"] = float(base_recall)
    best["adopted"] = bool(best["max_eo"] < base_eo - 0.02)
    return best


# ---------------------------------------------------------------------------
# Decision-curve analysis
# ---------------------------------------------------------------------------
def decision_curve(y_binary: np.ndarray, proba: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """Net benefit of the model vs treat-all / treat-none for one class."""
    n = len(y_binary)
    prevalence = float(y_binary.mean())
    rows = []
    for pt in thresholds:
        pred = proba >= pt
        tp = int((pred & y_binary).sum())
        fp = int((pred & ~y_binary).sum())
        nb_model = tp / n - fp / n * pt / (1 - pt)
        nb_all = prevalence - (1 - prevalence) * pt / (1 - pt)
        rows.append({"threshold": float(pt), "model": nb_model, "treat_all": nb_all, "treat_none": 0.0})
    return pd.DataFrame(rows)


def plot_decision_curves(y_test: np.ndarray, proba_test: np.ndarray) -> dict:
    """Save a two-panel DCA figure for AS and SLE; return summaries."""
    thresholds = np.arange(0.05, 0.61, 0.01)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    summary = {}
    for ax, (name, idx) in zip(axes, [("AS", AS_IDX), ("SLE", SLE_IDX)]):
        y_bin = (y_test == idx).astype(int)
        curve = decision_curve(y_bin, proba_test[:, idx], thresholds)
        ax.plot(curve["threshold"], curve["model"], label="model", color="#2f6f9f", lw=2)
        ax.plot(curve["threshold"], curve["treat_all"], label="treat all", color="#c0392b", ls="--")
        ax.axhline(0, label="treat none", color="#555555", ls=":")
        ax.set_ylim(-0.05, max(0.25, curve["model"].max() + 0.05))
        ax.set_xlabel("Threshold probability")
        ax.set_ylabel("Net benefit")
        ax.set_title(f"Decision curve - {name}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        best = curve.loc[curve["model"].idxmax()]
        summary[name] = {"max_net_benefit": float(best["model"]), "at_threshold": float(best["threshold"])}
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "v11_decision_curves.png", dpi=160)
    plt.close(fig)
    return summary


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    set_seed()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    params = load_params()

    train, val, test = load_splits()
    X_train, y_train = get_feature_target(train)
    X_val, y_val = get_feature_target(val)
    X_test, y_test = get_feature_target(test)
    y_train, y_val, y_test = encode_target(y_train), encode_target(y_val), encode_target(y_test)

    # -- 1. variant search on validation ----------------------------------
    variants = [
        ("base", False, 1.0, 1.0),
        ("weights_as2_rea15", False, 2.0, 1.5),
        ("interactions", True, 1.0, 1.0),
        ("weights_interactions", True, 2.0, 1.5),
    ]
    results, models = [], {}
    for name, augment, boost_as, boost_rea in variants:
        res = evaluate_variant(
            X_train, y_train, X_val, y_val, params, augment, boost_as, boost_rea
        )
        res.update({"name": name, "augment": augment, "boost_as": boost_as, "boost_rea": boost_rea})
        models[name] = res.pop("model")
        results.append(res)
        logger.info(
            "%s | macro-F1=%.4f recall=%.4f min-R=%.4f AS-R=%.4f FPR=%.4f",
            name, res["macro_f1"], res["macro_recall"], res["min_class_recall"],
            res["as_recall"], res["macro_fpr"],
        )
    winner = select_variant(results)
    winner_name = winner["name"]
    model = models[winner_name]
    augment = winner["augment"]
    logger.info("Winner: %s", winner_name)

    X_val_final = variant_frame(X_val, augment)
    X_test_final = variant_frame(X_test, augment)
    feature_names = list(X_val_final.columns)

    # -- 2. calibration + constrained thresholds + conformal --------------
    proba_val_raw = model.predict_proba(X_val_final)
    temperature = fit_temperature(proba_val_raw, y_val)
    proba_val = apply_temperature(proba_val_raw, temperature)
    tuning = tune_thresholds(y_val, proba_val, max_fpr=0.20, min_recall_floor=0.75, floor_weight=10.0)
    thresholds = tuning["thresholds"]
    q_hat = conformal_quantile(proba_val, y_val, alpha=0.10)
    logger.info("T=%.3f | q(alpha=0.10)=%.4f | thresholds=%s", temperature, q_hat, thresholds)

    # -- 3. fairness post-processing (selection on validation) -----------
    group_tuning = tune_sex_thresholds(y_val, proba_val, thresholds, val["gender"].tolist())
    group_overrides = group_tuning["overrides"] if group_tuning["adopted"] else {}
    logger.info(
        "Sex-specific thresholds: adopted=%s max-EO %.4f -> %.4f",
        group_tuning["adopted"], group_tuning["baseline_max_eo"], group_tuning["max_eo"],
    )

    # -- 4. single test evaluation ---------------------------------------
    proba_test_raw = model.predict_proba(X_test_final)
    proba_test = apply_temperature(proba_test_raw, temperature)
    if group_overrides:
        pred_test = apply_group_thresholds(
            proba_test, thresholds, group_overrides, test["gender"].tolist()
        )
    else:
        pred_test = apply_thresholds(proba_test, thresholds)
    test_argmax = compute_metrics(y_test, proba_test.argmax(axis=1), proba_test)
    test_metrics = compute_metrics(y_test, pred_test, proba_test)
    logger.info(
        "TEST argmax F1=%.4f | tuned F1=%.4f recall=%.4f top3=%.4f FPR=%.4f",
        test_argmax["macro_f1"], test_metrics["macro_f1"], test_metrics["macro_recall"],
        test_metrics["macro_top3_recall"], test_metrics["macro_fpr_ovr"],
    )

    # -- 5. statistical evaluation ---------------------------------------
    recall_ci = bootstrap_recall_ci(y_test, pred_test)
    sex_eo = equalized_odds(y_test, pred_test, test["gender"].reset_index(drop=True))
    age_band = pd.cut(test["age"], [17, 39, 64, 120], labels=["<40", "40-64", "65+"]).astype(str)
    age_eo = equalized_odds(y_test, pred_test, age_band.reset_index(drop=True))
    sex_eo_ci = bootstrap_eo_ci(y_test, pred_test, test["gender"], n_boot=200)
    age_eo_ci = bootstrap_eo_ci(y_test, pred_test, age_band, n_boot=200)
    conformal = conformal_report(proba_test, y_test, q_hat)
    conformal["target_coverage"] = 0.90
    dca = plot_decision_curves(y_test, proba_test)
    calibration = plot_reliability(y_test, proba_test_raw, proba_test)
    plot_roc_pr(y_test, proba_test)
    plot_confusion_matrix(
        test_metrics["confusion_matrix"], CLASS_ORDER,
        FIGURES_DIR / "v11_confusion_matrix.png", title="v1.1 (improved) - test split",
    )

    # -- 6. SHAP ----------------------------------------------------------
    explainer = shap.TreeExplainer(model)
    rng = np.random.RandomState(42)
    sample_idx = rng.choice(len(X_test_final), size=min(1000, len(X_test_final)), replace=False)
    shap_sample = X_test_final.iloc[sample_idx].reset_index(drop=True)
    shap_arr = shap_matrix(explainer, shap_sample)
    top_features = plot_shap_global(shap_arr, shap_sample)
    plot_shap_dependence(shap_arr, shap_sample, top_features)
    plot_local_examples(shap_arr, shap_sample, pred_test[sample_idx])

    # -- 7. bundle --------------------------------------------------------
    metadata = {
        "version": VERSION,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": sha256_file(RAW_EXCEL),
        "random_seed": 42,
        "algorithm": "XGBoost (XGBClassifier) + conformal + constrained thresholds",
        "hyperparameters": params,
        "feature_set": "extended" if augment else "base",
        "n_features": len(feature_names),
        "temperature": temperature,
        "variant": winner_name,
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
            "test_macro_f1": test_metrics["macro_f1"],
            "test_macro_recall": test_metrics["macro_recall"],
            "test_macro_top3_recall": test_metrics["macro_top3_recall"],
            "test_macro_fpr": test_metrics["macro_fpr_ovr"],
            "test_conformal_coverage": conformal["empirical_coverage"],
        },
    }
    bundle = {
        "model": model,
        "feature_names": feature_names,
        "class_order": CLASS_ORDER,
        "thresholds": thresholds,
        "temperature": temperature,
        "group_thresholds": group_overrides,
        "conformal": {"alpha": 0.10, "q": q_hat},
        "metadata": metadata,
    }
    joblib.dump(bundle, MODEL_PATH)
    digest = sha256_file(MODEL_PATH)
    MODEL_PATH.with_suffix(".sha256").write_text(digest, encoding="utf-8")
    logger.info("Saved %s (sha256=%s...)", MODEL_PATH, digest[:16])

    service = ModelService(MODEL_PATH)
    sample = X_test_final.iloc[[0]]
    latency = latency_stats(lambda: service.predict_frame(sample, explain=True), n_runs=100, warmup=5)

    per_class_recall = {c: test_metrics["per_class"][c]["recall"] for c in CLASS_ORDER}
    business = {
        "macro_recall_ge_0_80": test_metrics["macro_recall"] >= 0.80,
        "macro_recall": test_metrics["macro_recall"],
        "per_class_recall_ge_0_75": all(v >= 0.75 for v in per_class_recall.values()),
        "per_class_recall_ge_0_70": all(v >= 0.70 for v in per_class_recall.values()),
        "per_class_recall": per_class_recall,
        "control_fpr_lt_0_20": (test_metrics["control_fpr"] or 0) < 0.20,
        "control_fpr": test_metrics["control_fpr"],
        "macro_fpr_lt_0_20": test_metrics["macro_fpr_ovr"] < 0.20,
        "p95_latency_lt_300ms": latency["p95_ms"] < 300,
        "equalized_odds_sex_le_0_10": sex_eo["max_equalized_odds_diff"] <= 0.10,
        "equalized_odds_sex_macro_le_0_10": sex_eo["macro_equalized_odds_diff"] <= 0.10,
        "equalized_odds_age_le_0_10": age_eo["max_equalized_odds_diff"] <= 0.10,
        "equalized_odds_age_macro_le_0_10": age_eo["macro_equalized_odds_diff"] <= 0.10,
        "conformal_coverage_ge_target": conformal["empirical_coverage"] >= 0.88,
    }

    payload = {
        "version": VERSION,
        "variant_selection": {
            "rule": "feasible (macro-recall>=0.80, macro-FPR<0.20) then max(min_class_recall + 0.5*macro_recall)",
            "candidates": [
                {k: v for k, v in r.items() if k not in {"thresholds"}} for r in results
            ],
            "winner": winner_name,
            "winner_thresholds": winner["thresholds"],
        },
        "temperature": temperature,
        "thresholds": thresholds,
        "threshold_tuning": tuning,
        "test_argmax": test_argmax,
        "test": test_metrics,
        "bootstrap_recall_ci": recall_ci,
        "fairness": {
            "sex": sex_eo,
            "age_group": age_eo,
            "sex_max_eo_bootstrap": sex_eo_ci,
            "age_max_eo_bootstrap": age_eo_ci,
            "group_threshold_tuning": group_tuning,
        },
        "conformal": conformal,
        "decision_curves": dca,
        "calibration": calibration,
        "latency": latency,
        "business_targets": business,
        "shap_global_top_features": top_features,
        "artifact": {"path": str(MODEL_PATH), "sha256": digest},
    }
    update_metrics("final_model_v11", payload)
    save_json(payload, ARTIFACTS_DIR / "improvements.json")
    logger.info("v1.1 metrics saved to metrics.json (final_model_v11) and artifacts/improvements.json")


if __name__ == "__main__":
    main()
