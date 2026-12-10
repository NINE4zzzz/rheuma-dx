"""Pre-registered hypothesis tests H1-H4 on the training split.

Each hypothesis has an explicit metric, a minimum effect size and a
significance test, so that a rejection is as reportable as a confirmation.

H1  Adding autoantibodies to the base inflammatory panel improves macro-F1 by
    >= 5 percentage points.
H2  LightGBM with native missing-value handling beats logistic regression with
    median imputation on macro-recall by >= 5 p.p.
H3  Class-weighted LightGBM improves minority-class recall (SLE, PsA, ReA) by
    >= 10 p.p. while keeping macro-FPR below 0.20.
H4  The ANA x anti-dsDNA combination separates SLE better than either marker
    alone (AUC gain >= 0.01).

Usage::

    python -m src.models.hypotheses
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.stats import wilcoxon
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.preprocessing import (
    AUTOANTIBODY_PANEL,
    BASE_PANEL,
    CLASS_ORDER,
    get_feature_target,
    load_splits,
)
from src.models.evaluation import update_metrics
from src.models.thresholding import macro_fpr
from src.utils.io import ARTIFACTS_DIR, load_json, save_json
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
N_FOLDS = 10
MINORITY = ["systemic_lupus_erythematosus", "psoriatic_arthritis", "reactive_arthritis"]


def _params() -> dict:
    defaults = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "subsample": 0.9,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "class_weight": "balanced",
    }
    path = ARTIFACTS_DIR / "best_params.json"
    if path.exists():
        return {**defaults, **load_json(path).get("lightgbm", {})}
    return defaults


def _lgbm(params: dict) -> LGBMClassifier:
    return LGBMClassifier(random_state=42, n_jobs=-1, verbose=-1, **params)


def _logreg() -> Pipeline:
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(max_iter=3000, class_weight="balanced", random_state=42),
            ),
        ]
    )


def _per_fold(estimator, X: pd.DataFrame, y: np.ndarray, cv, metric_fn) -> np.ndarray:
    scores = []
    for train_idx, test_idx in cv.split(X, y):
        fitted = clone(estimator).fit(X.iloc[train_idx], y[train_idx])
        pred = fitted.predict(X.iloc[test_idx])
        scores.append(metric_fn(y[test_idx], pred))
    return np.asarray(scores, dtype=float)


def _compare(
    name: str,
    statement: str,
    metric: str,
    baseline_scores: np.ndarray,
    variant_scores: np.ndarray,
    min_effect: float,
    extra: dict | None = None,
) -> dict:
    diff = variant_scores - baseline_scores
    mean_diff = float(diff.mean())
    try:
        p_value = float(wilcoxon(variant_scores, baseline_scores, alternative="greater").pvalue)
    except ValueError:
        p_value = 1.0
    significant = p_value < 0.05
    met = (mean_diff >= min_effect) and significant
    return {
        "statement": statement,
        "metric": metric,
        "baseline_mean": round(float(baseline_scores.mean()), 4),
        "variant_mean": round(float(variant_scores.mean()), 4),
        "mean_diff": round(mean_diff, 4),
        "min_effect": min_effect,
        "p_value": round(p_value, 6),
        "alpha": 0.05,
        "n_folds": int(len(baseline_scores)),
        "criterion_met": bool(met),
        "conclusion": "not_rejected" if met else "rejected",
        "fold_scores": {
            "baseline": [round(float(v), 4) for v in baseline_scores],
            "variant": [round(float(v), 4) for v in variant_scores],
        },
        **(extra or {}),
    }


def main() -> None:
    set_seed()
    train, _, _ = load_splits()
    y = train["disease"].map({c: i for i, c in enumerate(CLASS_ORDER)}).to_numpy()
    cv = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    params = _params()
    results: dict = {"n_folds": N_FOLDS, "split": "train", "hypotheses": {}}

    # -- H1: autoantibody panel vs base panel ------------------------------
    X_base, _ = get_feature_target(train, BASE_PANEL)
    X_full, _ = get_feature_target(train, BASE_PANEL + AUTOANTIBODY_PANEL)
    h1_base = _per_fold(_lgbm(params), X_base, y, cv, lambda t, p: f1_score(t, p, average="macro"))
    h1_full = _per_fold(_lgbm(params), X_full, y, cv, lambda t, p: f1_score(t, p, average="macro"))
    results["hypotheses"]["H1"] = _compare(
        "H1",
        "Adding autoantibodies to the base panel improves macro-F1 by >= 5 p.p.",
        "macro_f1",
        h1_base,
        h1_full,
        0.05,
    )
    logger.info("H1: %s", results["hypotheses"]["H1"]["conclusion"])

    # -- H2: native NaN LightGBM vs median-imputed LogReg ------------------
    def macro_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(recall_score(y_true, y_pred, average="macro", zero_division=0))

    h2_lgbm = _per_fold(_lgbm(params), X_full, y, cv, macro_recall)
    h2_logreg = _per_fold(_logreg(), X_full, y, cv, macro_recall)
    results["hypotheses"]["H2"] = _compare(
        "H2",
        "LightGBM with native missing handling beats median-imputed LogReg on macro-recall by >= 5 p.p.",
        "macro_recall",
        h2_logreg,
        h2_lgbm,
        0.05,
    )
    logger.info("H2: %s", results["hypotheses"]["H2"]["conclusion"])

    # -- H3: class weights and minority recall ----------------------------
    def minority_recall(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        per_class = recall_score(y_true, y_pred, average=None, labels=list(range(len(CLASS_ORDER))), zero_division=0)
        return float(np.mean([per_class[CLASS_ORDER.index(c)] for c in MINORITY]))

    def fpr_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return macro_fpr(y_true, y_pred, len(CLASS_ORDER))

    unweighted = {**params, "class_weight": None}
    h3_unweighted = _per_fold(_lgbm(unweighted), X_full, y, cv, minority_recall)
    h3_weighted = _per_fold(_lgbm({**params, "class_weight": "balanced"}), X_full, y, cv, minority_recall)
    weighted_fpr = _per_fold(_lgbm({**params, "class_weight": "balanced"}), X_full, y, cv, fpr_metric)
    h3 = _compare(
        "H3",
        "Class weighting improves minority recall by >= 10 p.p. while macro-FPR stays < 0.20.",
        "minority_recall",
        h3_unweighted,
        h3_weighted,
        0.10,
        extra={
            "weighted_macro_fpr_mean": round(float(weighted_fpr.mean()), 4),
            "fpr_constraint": 0.20,
            "fpr_constraint_met": bool(weighted_fpr.mean() < 0.20),
        },
    )
    if not h3["fpr_constraint_met"]:
        h3["criterion_met"] = False
        h3["conclusion"] = "rejected"
    results["hypotheses"]["H3"] = h3
    logger.info("H3: %s", h3["conclusion"])

    # -- H4: ANA x anti-dsDNA interaction for SLE -------------------------
    sle = CLASS_ORDER.index("systemic_lupus_erythematosus")
    complete = train.dropna(subset=["ana", "anti_dsdna"])
    y_sle = (complete["disease"] == CLASS_ORDER[sle]).to_numpy()
    ana = complete["ana"].to_numpy()
    dsdna = complete["anti_dsdna"].to_numpy()
    auc_ana = float(roc_auc_score(y_sle, ana))
    auc_dsdna = float(roc_auc_score(y_sle, dsdna))
    auc_combo = float(roc_auc_score(y_sle, ana * dsdna))
    best_single = max(auc_ana, auc_dsdna)
    gain = auc_combo - best_single
    met_h4 = gain >= 0.01
    results["hypotheses"]["H4"] = {
        "statement": "ANA x anti-dsDNA separates SLE better than either marker alone (AUC gain >= 0.01).",
        "metric": "roc_auc_sle",
        "n_complete_cases": int(len(complete)),
        "auc_ana": round(auc_ana, 4),
        "auc_anti_dsdna": round(auc_dsdna, 4),
        "auc_interaction": round(auc_combo, 4),
        "best_single_auc": round(best_single, 4),
        "mean_diff": round(gain, 4),
        "min_effect": 0.01,
        "criterion_met": bool(met_h4),
        "conclusion": "not_rejected" if met_h4 else "rejected",
    }
    logger.info("H4: %s", results["hypotheses"]["H4"]["conclusion"])

    confirmed = [k for k, v in results["hypotheses"].items() if v["criterion_met"]]
    results["summary"] = {
        "not_rejected": confirmed,
        "rejected": [k for k in results["hypotheses"] if k not in confirmed],
        "requirement_at_least_one_not_rejected": bool(confirmed),
    }
    save_json(results, ARTIFACTS_DIR / "hypotheses.json")
    update_metrics("hypotheses", results)
    logger.info("Hypotheses saved: %s", results["summary"])


if __name__ == "__main__":
    main()
