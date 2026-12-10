"""Offline A/B analysis: champion LogReg vs challenger XGBoost.

This executes Phase 0 of ``docs/ab_test_plan.md`` on the held-out test split:
paired correctness, McNemar, bootstrap confidence intervals, guardrails and
subgroup fairness.  The prospective shadow/production phases require real
clinicians and an EMR feed and cannot be simulated on this dataset.

Usage::

    python -m src.models.ab_test
"""
from __future__ import annotations

import argparse
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

from src.data.preprocessing import CLASS_ORDER, get_feature_target, load_splits
from src.models.evaluation import encode_target, equalized_odds, latency_stats
from src.models.predict import ModelService
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)

PRIMARY_MARGIN = 0.05
ALPHA = 0.05
N_BOOTSTRAP = 10_000
BOOTSTRAP_SEED = 42

AGE_GROUP_LABELS = {0: "<40", 1: "40-64", 2: "65+"}


# --------------------------------------------------------------------------- #
# predictions
# --------------------------------------------------------------------------- #
def champion_predictions(test: pd.DataFrame) -> dict:
    """LogReg baseline: argmax probabilities (the champion decision rule)."""
    model = joblib.load(ARTIFACTS_DIR / "baseline_logreg.joblib")
    X, _ = get_feature_target(test)
    proba = np.asarray(model.predict_proba(X))
    classes = [CLASS_ORDER[int(c)] for c in model.classes_]
    order = np.argsort(proba, axis=1)[:, ::-1]
    return {
        "pred": np.array([classes[i] for i in proba.argmax(axis=1)]),
        "top3": [[classes[j] for j in row[:3]] for row in order],
        "confidence": proba.max(axis=1),
    }


def challenger_predictions(test: pd.DataFrame) -> dict:
    """XGBoost challenger with calibration and threshold rules (triage class)."""
    service = ModelService()
    frame = service.prepare_frame(test)
    rows = service.predict_frame(frame, explain=False)
    return {
        "pred": np.array([row["triage_class"] for row in rows]),
        "argmax": np.array([row["predicted_class"] for row in rows]),
        "top3": [[item["class_id"] for item in row["top3"]] for row in rows],
        "confidence": np.array([row["probability"] for row in rows]),
        "urgent": np.array([bool(row["urgent"]) for row in rows]),
    }


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def label_metrics(y_true: np.ndarray, y_pred: np.ndarray, top3: list[list[int]]) -> dict:
    """Label-based metrics shared by both models (no probabilities needed)."""
    n_classes = len(CLASS_ORDER)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    diag = np.diag(cm)

    recall = np.divide(diag, support, out=np.zeros(n_classes), where=support > 0)
    precision = np.divide(diag, predicted, out=np.zeros(n_classes), where=predicted > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros(n_classes),
        where=(precision + recall) > 0,
    )
    fp = predicted - diag
    tn = cm.sum() - support - predicted + diag
    fpr = np.divide(fp, fp + tn, out=np.full(n_classes, np.nan), where=(fp + tn) > 0)

    top3_hits = np.array([true in row for true, row in zip(y_true, top3)])
    per_class = {
        name: {
            "recall": float(recall[i]),
            "precision": float(precision[i]),
            "f1": float(f1[i]),
            "fpr_ovr": None if np.isnan(fpr[i]) else float(fpr[i]),
            "support": int(support[i]),
            "top3_recall": float(top3_hits[y_true == i].mean()) if (y_true == i).any() else 0.0,
        }
        for i, name in enumerate(CLASS_ORDER)
    }
    return {
        "n_samples": int(len(y_true)),
        "accuracy": float((y_true == y_pred).mean()),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
        "macro_fpr_ovr": float(np.nanmean(fpr)),
        "control_fpr": per_class.get("control", {}).get("fpr_ovr"),
        "top3_hit_rate": float(top3_hits.mean()),
        "macro_top3_recall": float(np.mean([v["top3_recall"] for v in per_class.values()])),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def mcnemar(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test for paired correctness (a = champion, b = challenger)."""
    only_a = int((correct_a & ~correct_b).sum())
    only_b = int((~correct_a & correct_b).sum())
    if only_a + only_b == 0:
        p_value = 1.0
    else:
        p_value = float(binomtest(min(only_a, only_b), only_a + only_b, 0.5).pvalue)
    return {
        "champion_only_correct": only_a,
        "challenger_only_correct": only_b,
        "discordant_pairs": only_a + only_b,
        "p_value": p_value,
    }


def bootstrap_macro_recall_delta(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    n_boot: int = N_BOOTSTRAP,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Stratified bootstrap 95% CI for challenger minus champion macro-recall."""
    rng = np.random.default_rng(seed)
    deltas = np.zeros(n_boot)
    present = 0
    for class_idx in range(len(CLASS_ORDER)):
        rows = np.flatnonzero(y_true == class_idx)
        if rows.size == 0:
            continue
        present += 1
        choices = rng.integers(0, rows.size, size=(n_boot, rows.size))
        sampled = rows[choices]
        recall_a = (pred_a[sampled] == class_idx).mean(axis=1)
        recall_b = (pred_b[sampled] == class_idx).mean(axis=1)
        deltas += recall_b - recall_a
    deltas /= max(present, 1)
    return {
        "mean": float(deltas.mean()),
        "ci_low": float(np.percentile(deltas, 2.5)),
        "ci_high": float(np.percentile(deltas, 97.5)),
        "p_boot_le_0": float((deltas <= 0).mean()),
        "n_bootstrap": n_boot,
    }


def cohens_h(p1: float, p2: float) -> float:
    """Effect size for two proportions."""
    return 2 * math.asin(math.sqrt(p2)) - 2 * math.asin(math.sqrt(p1))


def fairness_summary(y_true: np.ndarray, y_pred: np.ndarray, groups: pd.Series) -> dict:
    """Macro/max equalized-odds difference for one sensitive attribute."""
    result = equalized_odds(y_true, y_pred, groups.reset_index(drop=True))
    return {
        "groups": result["groups"],
        "macro_equalized_odds_diff": result["macro_equalized_odds_diff"],
        "max_equalized_odds_diff": result["max_equalized_odds_diff"],
    }


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def run(output_json: Path, output_md: Path) -> dict:
    set_seed()
    _, _, test = load_splits()
    y_true = encode_target(test["disease"])
    champion = champion_predictions(test)
    challenger = challenger_predictions(test)

    champion["pred_idx"] = np.array([CLASS_ORDER.index(c) for c in champion["pred"]])
    challenger["pred_idx"] = np.array([CLASS_ORDER.index(c) for c in challenger["pred"]])
    challenger["argmax_idx"] = np.array([CLASS_ORDER.index(c) for c in challenger["argmax"]])
    champion["top3_idx"] = [[CLASS_ORDER.index(c) for c in row] for row in champion["top3"]]
    challenger["top3_idx"] = [[CLASS_ORDER.index(c) for c in row] for row in challenger["top3"]]

    champion_metrics = label_metrics(y_true, champion["pred_idx"], champion["top3_idx"])
    challenger_metrics = label_metrics(y_true, challenger["pred_idx"], challenger["top3_idx"])
    challenger_argmax_metrics = label_metrics(y_true, challenger["argmax_idx"], challenger["top3_idx"])

    champion_top3 = np.array([y in row for y, row in zip(y_true, champion["top3_idx"])])
    challenger_top3 = np.array([y in row for y, row in zip(y_true, challenger["top3_idx"])])
    champion_top1 = champion["pred_idx"] == y_true
    challenger_top1 = challenger["pred_idx"] == y_true

    delta = challenger_metrics["macro_recall"] - champion_metrics["macro_recall"]
    bootstrap = bootstrap_macro_recall_delta(y_true, champion["pred_idx"], challenger["pred_idx"])
    mcnemar_top3 = mcnemar(champion_top3, challenger_top3)
    mcnemar_top1 = mcnemar(champion_top1, challenger_top1)

    sex_groups = test["gender"].reset_index(drop=True)
    age_groups = test["age_group"].map(AGE_GROUP_LABELS).reset_index(drop=True)
    fairness = {
        "champion": {
            "sex": fairness_summary(y_true, champion["pred_idx"], sex_groups),
            "age_group": fairness_summary(y_true, champion["pred_idx"], age_groups),
        },
        "challenger": {
            "sex": fairness_summary(y_true, challenger["pred_idx"], sex_groups),
            "age_group": fairness_summary(y_true, challenger["pred_idx"], age_groups),
        },
    }

    service = ModelService()
    frame = service.prepare_frame(test)
    champion_model = joblib.load(ARTIFACTS_DIR / "baseline_logreg.joblib")
    X, _ = get_feature_target(test)
    latency = {
        "champion": latency_stats(lambda: champion_model.predict_proba(X.iloc[[0]]), n_runs=60, warmup=5),
        "challenger": latency_stats(
            lambda: service.predict_frame(frame.iloc[[0]], explain=False), n_runs=60, warmup=5
        ),
    }

    uncertain_share = {
        "champion": float((champion["confidence"] < 0.5).mean()),
        "challenger": float((challenger["confidence"] < 0.5).mean()),
    }
    guardrails = {
        "macro_fpr_le_0_20": {
            "champion": champion_metrics["macro_fpr_ovr"] <= 0.20,
            "challenger": challenger_metrics["macro_fpr_ovr"] <= 0.20,
            "value_champion": champion_metrics["macro_fpr_ovr"],
            "value_challenger": challenger_metrics["macro_fpr_ovr"],
        },
        "control_fpr_le_0_20": {
            "champion": (champion_metrics["control_fpr"] or 0) <= 0.20,
            "challenger": (challenger_metrics["control_fpr"] or 0) <= 0.20,
        },
        "p95_latency_lt_300ms": {
            "champion": latency["champion"]["p95_ms"] < 300,
            "challenger": latency["challenger"]["p95_ms"] < 300,
        },
        "uncertain_share_lt_0_10_proxy": {
            "champion": uncertain_share["champion"] < 0.10,
            "challenger": uncertain_share["challenger"] < 0.10,
            "value_champion": uncertain_share["champion"],
            "value_challenger": uncertain_share["challenger"],
            "note": "proxy: max predicted probability < 0.5",
        },
        "urgent_precision_ge_0_50": {
            "champion": None,
            "challenger": None,
            "note": "not estimable offline: requires clinician-confirmed urgency labels",
        },
        "equalized_odds_le_0_10": {
            "challenger_sex_max": fairness["challenger"]["sex"]["max_equalized_odds_diff"],
            "challenger_age_max": fairness["challenger"]["age_group"]["max_equalized_odds_diff"],
            "challenger_sex_macro": fairness["challenger"]["sex"]["macro_equalized_odds_diff"],
            "challenger_age_macro": fairness["challenger"]["age_group"]["macro_equalized_odds_diff"],
            "challenger": (
                fairness["challenger"]["sex"]["max_equalized_odds_diff"] <= 0.10
                and fairness["challenger"]["age_group"]["max_equalized_odds_diff"] <= 0.10
            ),
        },
    }

    stopping_guardrails_ok = all(
        value["challenger"]
        for key, value in guardrails.items()
        if key in {"macro_fpr_le_0_20", "control_fpr_le_0_20", "p95_latency_lt_300ms"}
    )
    criteria = {
        "phase0_exit_criterion": bool(
            challenger_metrics["macro_recall"] >= champion_metrics["macro_recall"]
            and challenger_metrics["macro_fpr_ovr"] < 0.20
        ),
        "macro_recall_gain_ge_5pp": bool(delta >= PRIMARY_MARGIN),
        "mcnemar_top3_p_lt_0_05": bool(mcnemar_top3["p_value"] < ALPHA),
        "stopping_guardrails_ok": bool(stopping_guardrails_ok),
        "clinician_acceptance_not_lower": None,
    }
    if not criteria["phase0_exit_criterion"]:
        decision = "Phase 0 не пройдена: challenger хуже champion по macro-recall или FPR ≥ 0.20."
    elif not criteria["macro_recall_gain_ge_5pp"]:
        decision = (
            "Phase 0 пройдена (challenger не хуже по macro-recall, FPR < 0.20), "
            f"но финальный критерий +5 п.п. не выполнен ({delta * 100:+.2f} п.п.); "
            "финальное решение требует shadow-фазы с clinician acceptance."
        )
    elif not criteria["mcnemar_top3_p_lt_0_05"]:
        decision = "Challenger не признан победителем: McNemar не значим."
    elif not criteria["stopping_guardrails_ok"]:
        decision = "Challenger не признан победителем: нарушен guardrail."
    else:
        decision = (
            "Challenger проходит offline-критерии; требуется shadow-фаза "
            "для clinician acceptance и urgent precision."
        )

    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "design": "Phase 0 offline paired comparison on the held-out test split",
        "n_test": int(len(y_true)),
        "champion": {"model": "LogisticRegression (argmax)", **champion_metrics},
        "challenger": {"model": "XGBoost (temperature + thresholds)", **challenger_metrics},
        "challenger_argmax": challenger_argmax_metrics,
        "delta_macro_recall": {
            "point": float(delta),
            "bootstrap": bootstrap,
            "mcnemar_top1": mcnemar_top1,
            "mcnemar_top3": mcnemar_top3,
            "cohens_h_top3": cohens_h(champion_metrics["top3_hit_rate"], challenger_metrics["top3_hit_rate"]),
            "nnt_top3": (
                1 / abs(challenger_metrics["top3_hit_rate"] - champion_metrics["top3_hit_rate"])
                if challenger_metrics["top3_hit_rate"] != champion_metrics["top3_hit_rate"]
                else None
            ),
        },
        "urgent_rate_challenger": float(challenger["urgent"].mean()),
        "fairness": fairness,
        "latency": latency,
        "uncertain_share_proxy": uncertain_share,
        "guardrails": guardrails,
        "criteria": criteria,
        "decision": decision,
        "limitations": [
            "Проспективные фазы 1-2 (shadow и рандомизация encounter) не могут быть проведены без реальных врачей и EMR.",
            "Clinician acceptance и urgent precision недоступны на открытом датасете.",
            "Тестовая выборка использовалась для финальной оценки; это offline-сравнение, а не подтверждение в клинике.",
            "Rare-class recall имеет широкие доверительные интервалы (реактивный артрит: n=77).",
        ],
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_markdown(result), encoding="utf-8")
    logger.info("Offline A/B results written to %s and %s", output_json, output_md)
    return result


def _pct(value: float | None) -> str:
    return "н/д" if value is None else f"{value * 100:.1f}%"


def _num(value: float | None, digits: int = 3) -> str:
    return "н/д" if value is None else f"{value:.{digits}f}"


def render_markdown(result: dict) -> str:
    champion = result["champion"]
    challenger = result["challenger"]
    delta = result["delta_macro_recall"]
    boot = delta["bootstrap"]
    mc3 = delta["mcnemar_top3"]
    mc1 = delta["mcnemar_top1"]
    guard = result["guardrails"]
    fair = result["fairness"]
    nnt = "н/д" if delta["nnt_top3"] is None else f"{delta['nnt_top3']:.1f}"
    lines = [
        "# Offline A/B: LogReg (champion) vs XGBoost (challenger)",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Дизайн:** {result['design']} · "
        f"**n = {result['n_test']}**",
        "",
        "> Проспективный shadow/A-B с врачами и EMR в этом окружении провести нельзя. "
        "Выполнена офлайн-фаза 0 по заранее описанному плану: парное сравнение на holdout, "
        "McNemar, bootstrap-CI, guardrails и подгруппы.",
        "",
        "## 1. Primary: macro-recall",
        "",
        "| Модель | Macro-recall | Macro-F1 | Macro-FPR | Top-3 hit rate |",
        "|---|---:|---:|---:|---:|",
        f"| Champion (LogReg, argmax) | {_num(champion['macro_recall'], 4)} | {_num(champion['macro_f1'], 4)} | {_num(champion['macro_fpr_ovr'], 4)} | {_num(champion['top3_hit_rate'], 4)} |",
        f"| Challenger (XGBoost, thresholds) | {_num(challenger['macro_recall'], 4)} | {_num(challenger['macro_f1'], 4)} | {_num(challenger['macro_fpr_ovr'], 4)} | {_num(challenger['top3_hit_rate'], 4)} |",
        "",
        f"- Δ macro-recall = **{delta['point'] * 100:+.2f} п.п.** "
        f"(95% bootstrap CI {boot['ci_low'] * 100:+.2f}…{boot['ci_high'] * 100:+.2f}); "
        f"P(Δ ≤ 0) = {boot['p_boot_le_0']:.4f}.",
        f"- McNemar (top-3 hit): b = {mc3['champion_only_correct']}, c = {mc3['challenger_only_correct']}, "
        f"**p = {mc3['p_value']:.4g}**.",
        f"- McNemar (top-1): b = {mc1['champion_only_correct']}, c = {mc1['challenger_only_correct']}, "
        f"p = {mc1['p_value']:.4g}.",
        f"- Cohen's h (top-3) = {delta['cohens_h_top3']:.3f}; NNT = {nnt}.",
        "",
        "## 2. Guardrails",
        "",
        "| Guardrail | Champion | Challenger | Статус challenger |",
        "|---|---|---|---|",
        f"| Macro-FPR ≤ 0.20 | {_num(guard['macro_fpr_le_0_20']['value_champion'], 4)} | {_num(guard['macro_fpr_le_0_20']['value_challenger'], 4)} | {'✅' if guard['macro_fpr_le_0_20']['challenger'] else '❌'} |",
        f"| Control FPR ≤ 0.20 | {'✅' if guard['control_fpr_le_0_20']['champion'] else '❌'} | {'✅' if guard['control_fpr_le_0_20']['challenger'] else '❌'} | {'✅' if guard['control_fpr_le_0_20']['challenger'] else '❌'} |",
        f"| p95 latency < 300 мс | {_num(result['latency']['champion']['p95_ms'], 1)} мс | {_num(result['latency']['challenger']['p95_ms'], 1)} мс | {'✅' if guard['p95_latency_lt_300ms']['challenger'] else '❌'} |",
        f"| «Неуверенные» ответы < 10% (proxy) | {_pct(guard['uncertain_share_lt_0_10_proxy']['value_champion'])} | {_pct(guard['uncertain_share_lt_0_10_proxy']['value_challenger'])} | {'✅' if guard['uncertain_share_lt_0_10_proxy']['challenger'] else '❌'} |",
        "| Urgent precision ≥ 0.50 | н/д | н/д | ⚪ не измеримо офлайн |",
        "",
        "### Fairness (equalized odds)",
        "",
        "| Атрибут | Champion max | Challenger max | Challenger macro | Guardrail ≤ 0.10 |",
        "|---|---:|---:|---:|---|",
        f"| Пол | {_num(fair['champion']['sex']['max_equalized_odds_diff'])} | {_num(fair['challenger']['sex']['max_equalized_odds_diff'])} | {_num(fair['challenger']['sex']['macro_equalized_odds_diff'])} | {'✅' if fair['challenger']['sex']['max_equalized_odds_diff'] <= 0.10 else '⚠️'} |",
        f"| Возраст | {_num(fair['champion']['age_group']['max_equalized_odds_diff'])} | {_num(fair['challenger']['age_group']['max_equalized_odds_diff'])} | {_num(fair['challenger']['age_group']['macro_equalized_odds_diff'])} | {'✅' if fair['challenger']['age_group']['max_equalized_odds_diff'] <= 0.10 else '⚠️'} |",
        "",
        "## 3. Решение по заранее заданным критериям",
        "",
        "| Критерий | Статус |",
        "|---|---|",
        f"| Phase 0: challenger не хуже по macro-recall и FPR < 0.20 | {'✅' if result['criteria']['phase0_exit_criterion'] else '❌'} |",
        f"| Прирост macro-recall ≥ 5 п.п. | {'✅' if result['criteria']['macro_recall_gain_ge_5pp'] else '❌'} ({delta['point'] * 100:+.2f} п.п.) |",
        f"| McNemar p < 0.05 (top-3) | {'✅' if result['criteria']['mcnemar_top3_p_lt_0_05'] else '❌'} (p = {mc3['p_value']:.4g}) |",
        f"| Stop-guardrails не нарушены | {'✅' if result['criteria']['stopping_guardrails_ok'] else '❌'} |",
        "| Clinician acceptance не ниже | ⚪ не измеримо офлайн |",
        "",
        f"**Итог:** {result['decision']}",
        "",
        "## 4. Ограничения",
        "",
    ]
    lines.extend(f"- {item}" for item in result["limitations"])
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the offline A/B analysis.")
    parser.add_argument("--output-json", type=Path, default=ARTIFACTS_DIR / "ab_test_results.json")
    parser.add_argument("--output-md", type=Path, default=Path("docs/ab_test_results.md"))
    args = parser.parse_args()
    result = run(args.output_json, args.output_md)
    print(json.dumps({k: result[k] for k in ("delta_macro_recall", "decision")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
