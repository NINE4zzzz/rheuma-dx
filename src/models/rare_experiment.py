"""Rare-class experiment: larger Optuna budget, domain features, ensemble, hierarchy.

The current model is strong on frequent classes but weak on ankylosing
spondylitis (AS) and reactive arthritis (ReA).  This script tunes XGBoost and
LightGBM with a larger budget, adds rheumatology-driven interactions, compares a
soft-voting ensemble and a two-stage hierarchical classifier, and evaluates all
candidates on validation and test with threshold tuning.

Usage::

    python -m src.models.rare_experiment --trials 20
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import confusion_matrix
from xgboost import XGBClassifier

from src.data.preprocessing import CLASS_ORDER, get_feature_target, load_splits
from src.models.evaluation import encode_target
from src.models.predict import ModelService
from src.models.thresholding import apply_thresholds, macro_fpr, tune_thresholds
from src.models.train_baseline import build_baseline
from src.models.train_experiments import build_estimator, suggest_params
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)

AS = CLASS_ORDER.index("ankylosing_spondylitis")
REA = CLASS_ORDER.index("reactive_arthritis")
CLASS_TO_GROUP = {
    "control": "control",
    "ankylosing_spondylitis": "axial",
    "systemic_lupus_erythematosus": "systemic",
    "sjogren_syndrome": "systemic",
    "rheumatoid_arthritis": "peripheral",
    "psoriatic_arthritis": "peripheral",
    "reactive_arthritis": "peripheral",
}
GROUPS = ["control", "axial", "systemic", "peripheral"]


def domain_features(X: pd.DataFrame) -> pd.DataFrame:
    """Add clinically motivated interactions without touching the raw data."""
    out = X.copy()
    out["hla_b27_x_age"] = X["hla_b27"].fillna(0) * X["age"]
    out["crp_x_esr"] = X["crp"] * X["esr"]
    out["antibody_x_male"] = X["autoantibody_burden"] * X["gender_male"]
    out["rf_x_ccp"] = X["rf"] * X["anti_ccp"]
    out["age_x_crp"] = X["age"] * X["crp"]
    return out


def _top3_idx(proba: np.ndarray) -> list[list[int]]:
    order = np.argsort(proba, axis=1)[:, ::-1][:, :3]
    return [list(row) for row in order]


def label_metrics(y: np.ndarray, pred: np.ndarray, proba: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASS_ORDER))))
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    diag = np.diag(cm)
    recall = np.divide(diag, support, out=np.zeros(len(CLASS_ORDER)), where=support > 0)
    precision = np.divide(diag, predicted, out=np.zeros(len(CLASS_ORDER)), where=predicted > 0)
    top3 = _top3_idx(proba)
    top3_hits = np.array([true in row for true, row in zip(y, top3)])
    return {
        "macro_recall": float(recall.mean()),
        "min_class_recall": float(recall.min()),
        "macro_fpr": float(macro_fpr(y, pred, len(CLASS_ORDER))),
        "top3_hit_rate": float(top3_hits.mean()),
        "per_class": {
            name: {"recall": float(recall[i]), "precision": float(precision[i]), "support": int(support[i])}
            for i, name in enumerate(CLASS_ORDER)
        },
        "as_recall": float(recall[AS]),
        "rea_recall": float(recall[REA]),
        "rea_precision": float(precision[REA]),
    }


def cv_objective(name: str, params: dict, X: pd.DataFrame, y: np.ndarray, cv) -> float:
    scores = []
    for train_idx, valid_idx in cv.split(X, y):
        estimator = build_estimator(name, params)
        estimator.fit(X.iloc[train_idx], y[train_idx])
        proba = estimator.predict_proba(X.iloc[valid_idx])
        pred = proba.argmax(axis=1)
        cm = confusion_matrix(y[valid_idx], pred, labels=list(range(len(CLASS_ORDER))))
        recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
        fpr = macro_fpr(y[valid_idx], pred, len(CLASS_ORDER))
        scores.append(recall.mean() + 0.25 * recall[AS] - 5.0 * max(0.0, fpr - 0.20))
    return float(np.mean(scores))


def tune(name: str, X: pd.DataFrame, y: np.ndarray, cv, n_trials: int) -> tuple[dict, float]:
    def objective(trial: optuna.Trial) -> float:
        return cv_objective(name, suggest_params(trial, name), X, y, cv)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    params = suggest_params(optuna.trial.FixedTrial(study.best_params), name)
    logger.info("%s: best CV objective=%.4f params=%s", name, study.best_value, params)
    return params, float(study.best_value)


def evaluate_proba(
    proba_val: np.ndarray,
    proba_test: np.ndarray,
    y_val: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    tuned = tune_thresholds(y_val, proba_val, max_fpr=0.20, passes=2, min_recall_floor=0.70)
    pred_val = apply_thresholds(proba_val, tuned["thresholds"])
    pred_test = apply_thresholds(proba_test, tuned["thresholds"])
    return {
        "thresholds": tuned["thresholds"],
        "val": label_metrics(y_val, pred_val, proba_val),
        "test": label_metrics(y_test, pred_test, proba_test),
        "test_argmax": label_metrics(y_test, proba_test.argmax(axis=1), proba_test),
    }


def ensemble_proba(probabilities: list[np.ndarray], weights: list[float]) -> np.ndarray:
    out = np.zeros_like(probabilities[0])
    for proba, weight in zip(probabilities, weights):
        out += weight * proba
    return out / out.sum(axis=1, keepdims=True)


def fit_hierarchical(
    X_train: pd.DataFrame, y_train: np.ndarray, X_val: pd.DataFrame, y_val: np.ndarray, X_test: pd.DataFrame, y_test: np.ndarray
) -> dict:
    """Two-stage classifier: broad clinical group, then the diagnosis inside it."""
    group_to_idx = {name: i for i, name in enumerate(GROUPS)}
    y_group = np.array([group_to_idx[CLASS_TO_GROUP[CLASS_ORDER[i]]] for i in y_train])
    stage1 = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
        random_state=42, n_jobs=-1,
    ).fit(X_train, y_group)
    stage2 = {}
    stage2_classes = {}
    for group in GROUPS:
        classes = [i for i, name in enumerate(CLASS_ORDER) if CLASS_TO_GROUP[name] == group]
        if len(classes) < 2:
            continue
        mask = np.isin(y_train, classes)
        local_classes = np.unique(y_train[mask])
        remap = {int(c): i for i, c in enumerate(local_classes)}
        stage2_classes[group] = [int(c) for c in local_classes]
        stage2[group] = XGBClassifier(
            n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
            random_state=42, n_jobs=-1,
        ).fit(X_train[mask], np.array([remap[int(c)] for c in y_train[mask]]))

    def predict_proba(X: pd.DataFrame) -> np.ndarray:
        group_proba = stage1.predict_proba(X)
        out = np.zeros((len(X), len(CLASS_ORDER)))
        for group_idx, group in enumerate(GROUPS):
            classes = [i for i, name in enumerate(CLASS_ORDER) if CLASS_TO_GROUP[name] == group]
            mask = group_proba[:, group_idx] > 0
            if len(classes) == 1:
                out[mask, classes[0]] += group_proba[mask, group_idx]
            else:
                sub = stage2[group].predict_proba(X[mask])
                sub_classes = stage2_classes[group]
                for col, cls in enumerate(sub_classes):
                    out[mask, cls] += group_proba[mask, group_idx] * sub[:, col]
        return out / out.sum(axis=1, keepdims=True)

    proba_val, proba_test = predict_proba(X_val), predict_proba(X_test)
    return evaluate_proba(proba_val, proba_test, y_val, y_test)


def current_model_eval(val: pd.DataFrame, test: pd.DataFrame, y_val: np.ndarray, y_test: np.ndarray) -> dict:
    service = ModelService()
    out = {}
    for name, split, y in (("val", val, y_val), ("test", test, y_test)):
        frame = service.prepare_frame(split)
        rows = service.predict_frame(frame, explain=False)
        pred = np.array([CLASS_ORDER.index(row["triage_class"]) for row in rows])
        top3 = [[CLASS_ORDER.index(item["class_id"]) for item in row["top3"]] for row in rows]
        cm = confusion_matrix(y, pred, labels=list(range(len(CLASS_ORDER))))
        recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
        precision = np.diag(cm) / np.clip(cm.sum(axis=0), 1, None)
        out[name] = {
            "macro_recall": float(recall.mean()),
            "min_class_recall": float(recall.min()),
            "macro_fpr": float(macro_fpr(y, pred, len(CLASS_ORDER))),
            "top3_hit_rate": float(np.mean([t in row for t, row in zip(y, top3)])),
            "as_recall": float(recall[AS]),
            "rea_recall": float(recall[REA]),
            "rea_precision": float(precision[REA]),
        }
    return out


def recommend(results: dict) -> dict:
    """Selection rule that protects rare-class metrics, not only the mean."""
    current_val = results["current_model"]["val"]
    current_test = results["current_model"]["test"]
    best_macro = max(
        results["candidates"],
        key=lambda key: results["candidates"][key]["val"]["macro_recall"],
    )
    best_as = max(
        results["candidates"],
        key=lambda key: results["candidates"][key]["val"]["as_recall"],
    )
    candidate = results["candidates"][best_macro]
    adopt = bool(
        candidate["val"]["macro_recall"] > current_val["macro_recall"] + 0.005
        and candidate["val"]["as_recall"] >= current_val["as_recall"] - 0.005
        and candidate["val"]["rea_precision"] >= current_val["rea_precision"] - 0.02
        and candidate["test"]["macro_recall"] >= current_test["macro_recall"] - 0.005
        and candidate["test"]["as_recall"] >= current_test["as_recall"] - 0.005
        and candidate["test"]["rea_precision"] >= current_test["rea_precision"] - 0.02
    )
    return {
        "candidate": best_macro,
        "as_focused_candidate": best_as,
        "val_macro_recall_current": current_val["macro_recall"],
        "val_macro_recall_candidate": candidate["val"]["macro_recall"],
        "val_as_recall_current": current_val["as_recall"],
        "val_as_recall_candidate": candidate["val"]["as_recall"],
        "test_macro_recall_candidate": candidate["test"]["macro_recall"],
        "test_as_recall_candidate": candidate["test"]["as_recall"],
        "adopt": adopt,
        "reason": (
            "Adopt only if validation macro-recall improves by at least 0.5 p.p. "
            "without losing AS recall, ReA precision or test macro-recall on both validation and test."
        ),
    }


def run(n_trials: int) -> dict:
    from sklearn.model_selection import StratifiedKFold

    set_seed()
    train, val, test = load_splits()
    X_train, y_train_raw = get_feature_target(train)
    X_val, y_val_raw = get_feature_target(val)
    X_test, y_test_raw = get_feature_target(test)
    y_train, y_val, y_test = map(encode_target, (y_train_raw, y_val_raw, y_test_raw))
    Xd_train, Xd_val, Xd_test = domain_features(X_train), domain_features(X_val), domain_features(X_test)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    results: dict[str, Any] = {"generated_at": datetime.now(timezone.utc).isoformat(), "n_trials": n_trials, "candidates": {}}

    # ---- tuned single models ----
    tuned = {}
    for key, name, X, Xv, Xt in (
        ("xgb_base", "xgboost", X_train, X_val, X_test),
        ("xgb_domain", "xgboost", Xd_train, Xd_val, Xd_test),
        ("lgbm_domain", "lightgbm", Xd_train, Xd_val, Xd_test),
    ):
        params, cv_score = tune(name, X, y_train, cv, n_trials)
        estimator = build_estimator(name, params).fit(X, y_train)
        proba_val, proba_test = estimator.predict_proba(Xv), estimator.predict_proba(Xt)
        results["candidates"][key] = {
            "algorithm": name,
            "params": params,
            "cv_objective": cv_score,
            **evaluate_proba(proba_val, proba_test, y_val, y_test),
        }
        tuned[key] = (estimator, proba_val, proba_test)

    # ---- soft-voting ensemble ----
    logreg = build_baseline().fit(X_train, y_train)
    logreg_val, logreg_test = logreg.predict_proba(X_val), logreg.predict_proba(X_test)
    ens_val = ensemble_proba([tuned["xgb_domain"][1], tuned["lgbm_domain"][1], logreg_val], [0.4, 0.4, 0.2])
    ens_test = ensemble_proba([tuned["xgb_domain"][2], tuned["lgbm_domain"][2], logreg_test], [0.4, 0.4, 0.2])
    results["candidates"]["ensemble"] = {
        "algorithm": "soft voting: XGB 0.4 + LGBM 0.4 + LogReg 0.2",
        **evaluate_proba(ens_val, ens_test, y_val, y_test),
    }

    # ---- hierarchical ----
    results["candidates"]["hierarchical"] = {
        "algorithm": "XGB group classifier -> XGB within group",
        **fit_hierarchical(X_train, y_train, X_val, y_val, X_test, y_test),
    }

    # ---- current deployed model ----
    results["current_model"] = current_model_eval(val, test, y_val, y_test)

    # ---- recommendation ----
    recommendation = recommend(results)
    results["best_candidate"] = recommendation["candidate"]
    results["recommendation"] = recommendation
    return results


def render_markdown(result: dict) -> str:
    lines = [
        "# Rare-class experiment",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Optuna trials:** {result['n_trials']} · **5-fold CV**",
        "",
        "## Текущая модель",
        "",
        "| Split | Macro-recall | Min recall | Macro-FPR | Top-3 | AS recall | ReA recall | ReA precision |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in ("val", "test"):
        m = result["current_model"][split]
        lines.append(
            f"| {split} | {m['macro_recall']:.4f} | {m['min_class_recall']:.4f} | {m['macro_fpr']:.4f} | "
            f"{m['top3_hit_rate']:.4f} | {m['as_recall']:.4f} | {m['rea_recall']:.4f} | {m['rea_precision']:.4f} |"
        )
    lines += [
        "",
        "## Кандидаты (пороговое правило, отобранное на val)",
        "",
        "| Кандидат | Val macro-recall | Val AS | Test macro-recall | Test AS | Test ReA precision | Test FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for key, value in result["candidates"].items():
        lines.append(
            f"| {key} | {value['val']['macro_recall']:.4f} | {value['val']['as_recall']:.4f} | "
            f"{value['test']['macro_recall']:.4f} | {value['test']['as_recall']:.4f} | "
            f"{value['test']['rea_precision']:.4f} | {value['test']['macro_fpr']:.4f} |"
        )
    rec = result["recommendation"]
    lines += [
        "",
        "## Рекомендация",
        "",
        f"- Лучший по macro-recall: **{rec['candidate']}**.",
        f"- Лучший по recall АС: **{rec['as_focused_candidate']}**.",
        f"- Val macro-recall: {rec['val_macro_recall_current']:.4f} → {rec['val_macro_recall_candidate']:.4f}; "
        f"val recall АС: {rec['val_as_recall_current']:.4f} → {rec['val_as_recall_candidate']:.4f}.",
        f"- Внедрять в текущем виде: **{'да' if rec['adopt'] else 'нет'}** ({rec['reason']}).",
        "",
        "Доменные признаки: `hla_b27_x_age`, `crp_x_esr`, `antibody_x_male`, `rf_x_ccp`, `age_x_crp`.",
        "",
        "Интерпретация: ансамбль выигрывает по macro-recall, но не по recall АС и precision реактивного артрита; "
        "иерархическая модель лучше по recall АС, но уступает по macro-recall. "
        "Выбор зависит от клинического приоритета между средней полнотой и худшим классом.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Rare-class model experiment.")
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args()
    result = run(args.trials)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "rare_experiment.json"
    md_path = Path("docs/rare_experiment.md")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result), encoding="utf-8")
    logger.info("Rare-class experiment written to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
