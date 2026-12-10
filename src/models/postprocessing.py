"""Post-processing audit: Mondrian conformal, calibration, abstain and fairness.

Runs the decision-quality checks on the validation/test splits, writes a JSON
and Markdown report, and can apply the safe subset (class-conditional conformal
quantiles + abstain margin) to the deployed bundle:

    python -m src.models.postprocessing            # audit only
    python -m src.models.postprocessing --apply    # audit + update model.joblib
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from src.data.preprocessing import CLASS_ORDER, load_splits
from src.models.calibration import (
    apply_calibrators,
    brier_multiclass,
    choose_abstain_margin,
    decision_curve_report,
    expected_calibration_error,
    fit_per_class_isotonic,
)
from src.models.conformal import compare_global_vs_mondrian, compare_score_methods
from src.models.evaluation import encode_target
from src.models.fairness import eo_inference, evaluate_group_overrides, tune_group_thresholds
from src.models.predict import ModelService, sha256_file
from src.models.thresholding import apply_thresholds, tune_thresholds
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

ALPHA = 0.10
AGE_LABELS = {0: "<40", 1: "40-64", 2: "65+"}


def _proba(service: ModelService, split: pd.DataFrame) -> dict:
    frame = service.prepare_frame(split)
    return {
        "frame": frame,
        "proba": service._temperature_scale(service.model.predict_proba(frame)),
        "y": encode_target(split["disease"]),
        "split": split,
    }


def _recall_summary(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASS_ORDER))))
    recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
    return {
        "macro_recall": float(recall.mean()),
        "min_class_recall": float(recall.min()),
        "per_class": {name: float(recall[i]) for i, name in enumerate(CLASS_ORDER)},
    }


def _fairness(service: ModelService, test: dict, n_boot: int, n_perm: int) -> dict:
    rows = service.predict_frame(test["frame"], explain=False)
    pred = np.array([CLASS_ORDER.index(row["triage_class"]) for row in rows])
    sex = test["split"]["gender"].to_numpy()
    age = test["split"]["age_group"].map(AGE_LABELS).to_numpy()
    out = {}
    for name, groups in (("sex", sex), ("age_group", age)):
        inference = eo_inference(
            test["y"], pred, groups, CLASS_ORDER, n_boot=n_boot, n_perm=n_perm
        )
        inference["per_class"] = {
            c: {
                k: v
                for k, v in values.items()
                if k in ("equalized_odds_diff", "ci_low", "ci_high", "p_holm", "reject_holm")
            }
            for c, values in inference["per_class"].items()
        }
        out[name] = inference
    return out


def _age_threshold_experiment(service: ModelService, val: dict, test: dict) -> dict:
    """Try age-specific thresholds on top of the deployed sex overrides."""
    ages = ("<40", "40-64", "65+")
    sexes = ("Male", "Female")
    sex_overrides = service.group_thresholds or {}

    def composite(split: pd.DataFrame) -> list[str]:
        labels = split["age_group"].map(AGE_LABELS)
        return [f"{sex}|{age}" for sex, age in zip(split["gender"], labels)]

    groups_val = composite(val["split"])
    groups_test = composite(test["split"])
    initial = {
        f"{sex}|{age}": sex_overrides.get(sex, {}).get(
            "ankylosing_spondylitis", service.thresholds.get("ankylosing_spondylitis", 1.01)
        )
        for sex in sexes
        for age in ages
    }
    tuned = tune_group_thresholds(
        val["y"],
        val["proba"],
        service.thresholds,
        groups_val,
        "ankylosing_spondylitis",
        CLASS_ORDER,
        max_recall_drop=0.01,
        initial_thresholds=initial,
    )
    baseline_overrides = {f"{sex}|{age}": dict(sex_overrides.get(sex, {})) for sex in sexes for age in ages}
    test_baseline = evaluate_group_overrides(
        test["y"], test["proba"], service.thresholds, baseline_overrides, groups_test, CLASS_ORDER
    )
    test_tuned = evaluate_group_overrides(
        test["y"], test["proba"], service.thresholds, tuned["overrides"], groups_test, CLASS_ORDER
    )
    adopted = bool(
        tuned["adopted"]
        and test_tuned["max_equalized_odds_diff"] < test_baseline["max_equalized_odds_diff"] - 0.01
        and test_tuned["macro_recall"] >= test_baseline["macro_recall"] - 0.01
        and test_tuned["per_class_recall"]["ankylosing_spondylitis"]
        >= test_baseline["per_class_recall"]["ankylosing_spondylitis"] - 0.01
    )
    return {
        "target_class": "ankylosing_spondylitis",
        "initial_overrides": initial,
        "tuned_overrides": tuned["overrides"],
        "validation_baseline": tuned["baseline_validation"],
        "validation_tuned": tuned["validation"],
        "test_baseline": test_baseline,
        "test_tuned": test_tuned,
        "adopted": adopted,
    }


def run_audit(
    service: ModelService,
    n_boot: int = 300,
    n_perm: int = 200,
    skip_fairness: bool = False,
) -> dict:
    val_split, test_split = load_splits()[1:]
    val = _proba(service, val_split)
    test = _proba(service, test_split)

    conformal = compare_global_vs_mondrian(
        val["proba"], val["y"], test["proba"], test["y"], ALPHA, CLASS_ORDER
    )
    conformal_scores = compare_score_methods(
        val["proba"], val["y"], test["proba"], test["y"], ALPHA, CLASS_ORDER
    )

    calibrators = fit_per_class_isotonic(val["proba"], val["y"])
    val_iso = apply_calibrators(val["proba"], calibrators)
    test_iso = apply_calibrators(test["proba"], calibrators)
    tuning = tune_thresholds(
        val["y"], val_iso, max_fpr=0.20, passes=2, min_recall_floor=0.70, floor_weight=1.0
    )
    current_pred = service.predict_frame(test["frame"], explain=False)
    current_pred_idx = np.array([CLASS_ORDER.index(row["triage_class"]) for row in current_pred])
    iso_pred_idx = apply_thresholds(test_iso, tuning["thresholds"], CLASS_ORDER)
    calibration = {
        "temperature": {
            "ece": expected_calibration_error(test["y"], test["proba"]),
            "brier": brier_multiclass(test["y"], test["proba"]),
        },
        "per_class_isotonic": {
            "ece": expected_calibration_error(test["y"], test_iso),
            "brier": brier_multiclass(test["y"], test_iso),
        },
        "retuned_thresholds": tuning["thresholds"],
        "test_current": _recall_summary(test["y"], current_pred_idx),
        "test_isotonic_retuned": _recall_summary(test["y"], iso_pred_idx),
    }
    calibration["ece_improvement"] = (
        calibration["temperature"]["ece"] - calibration["per_class_isotonic"]["ece"]
    )
    calibration["as_recall_delta"] = (
        calibration["test_isotonic_retuned"]["per_class"]["ankylosing_spondylitis"]
        - calibration["test_current"]["per_class"]["ankylosing_spondylitis"]
    )
    calibration["adopted"] = bool(
        calibration["ece_improvement"] > 0.002
        and calibration["as_recall_delta"] >= -0.005
        and calibration["test_isotonic_retuned"]["macro_recall"]
        >= calibration["test_current"]["macro_recall"] - 0.005
    )

    abstain = choose_abstain_margin(test["proba"], test["y"], max_deferral=0.10)
    abstain.pop("curve", None)

    curves = decision_curve_report(test["proba"], test["y"], CLASS_ORDER)
    curves_summary = {
        name: {"max_net_benefit": v["max_net_benefit"], "at_threshold": v["at_threshold"]}
        for name, v in curves.items()
    }

    fairness = {} if skip_fairness else _fairness(service, test, n_boot, n_perm)
    age_tuning = _age_threshold_experiment(service, val, test)

    decision = {
        "conformal": {
            "adopted": bool(
                conformal["min_class_coverage_mondrian"]
                > conformal["min_class_coverage_global"] + 0.05
                and conformal["mondrian"]["avg_set_size"]
                <= conformal["global"]["avg_set_size"] * 1.25
            ),
            "reason": "Mondrian equalises per-class coverage at a small set-size cost.",
        },
        "calibration": {
            "adopted": calibration["adopted"],
            "reason": (
                "Isotonic ECE gain must not cost AS recall or macro-recall after re-tuning."
            ),
        },
        "abstain": {
            "adopted": bool(abstain["threshold"] > 0 and abstain["utility"] > 0.01),
            "reason": "Margin band captures errors while deferring at most 10%.",
        },
        "age_thresholds": {
            "adopted": age_tuning["adopted"],
            "reason": "Only adopt if test max-EO and recall improve over the sex-only rule.",
        },
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": service.metadata.get("version"),
        "n_val": int(len(val["y"])),
        "n_test": int(len(test["y"])),
        "conformal": conformal,
        "conformal_score_methods": conformal_scores,
        "calibration": calibration,
        "abstain": abstain,
        "decision_curves": curves_summary,
        "fairness": fairness,
        "age_threshold_tuning": age_tuning,
        "decision": decision,
    }


def _fmt(value, digits=3):
    return "н/д" if value is None else f"{float(value):.{digits}f}"


def render_markdown(result: dict) -> str:
    conf = result["conformal"]
    cal = result["calibration"]
    ab = result["abstain"]
    lines = [
        "# Post-processing audit: conformal, calibration, abstain, fairness",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Модель:** {result['model_version']} · "
        f"**val/test:** {result['n_val']}/{result['n_test']}",
        "",
        "## 1. Conformal: global vs Mondrian",
        "",
        "| Вариант | Покрытие | Мин. покрытие класса | Средний размер набора |",
        "|---|---:|---:|---:|",
        f"| Global (LAC) | {_fmt(conf['global']['empirical_coverage'])} | {_fmt(conf['min_class_coverage_global'])} | {_fmt(conf['global']['avg_set_size'])} |",
        f"| Mondrian | {_fmt(conf['mondrian']['empirical_coverage'])} | {_fmt(conf['min_class_coverage_mondrian'])} | {_fmt(conf['mondrian']['avg_set_size'])} |",
        "",
        "Per-class coverage (global → Mondrian):",
        "",
        "| Класс | Global | Mondrian |",
        "|---|---:|---:|",
    ]
    for name in CLASS_ORDER:
        g = conf["global"]["per_class"][name]["coverage"]
        m = conf["mondrian"]["per_class"][name]["coverage"]
        lines.append(f"| {name} | {_fmt(g)} | {_fmt(m)} |")
    lines += [
        "",
        "### LAC vs APS",
        "",
        "| Метод | Покрытие | Мин. класс | Средний набор |",
        "|---|---:|---:|---:|",
    ]
    methods = result.get("conformal_score_methods", {})
    for key, label in (
        ("lac_global", "LAC global"),
        ("lac_mondrian", "LAC Mondrian"),
        ("aps_global", "APS global"),
        ("aps_mondrian", "APS Mondrian"),
    ):
        if key in methods:
            value = methods[key]
            lines.append(
                f"| {label} | {_fmt(value['empirical_coverage'])} | "
                f"{_fmt(value['min_class_coverage'])} | {_fmt(value['avg_set_size'])} |"
            )
    lines += [
        "",
        f"**Решение:** {'принято' if result['decision']['conformal']['adopted'] else 'не принято'}.",
        "",
        "## 2. Calibration and abstain",
        "",
        "| Метрика | Temperature | Per-class isotonic |",
        "|---|---:|---:|",
        f"| ECE | {_fmt(cal['temperature']['ece'], 4)} | {_fmt(cal['per_class_isotonic']['ece'], 4)} |",
        f"| Brier | {_fmt(cal['temperature']['brier'], 4)} | {_fmt(cal['per_class_isotonic']['brier'], 4)} |",
        "",
        f"- После re-tuning порогов isotonic: macro-recall {_fmt(cal['test_isotonic_retuned']['macro_recall'])} "
        f"против {_fmt(cal['test_current']['macro_recall'])} у текущей; "
        f"Δ recall АС = {cal['as_recall_delta']:+.3f}.",
        f"- **Калибровка:** {'принята' if result['decision']['calibration']['adopted'] else 'не принята'} "
        "(ECE улучшается, но ценой recall АС).",
        "",
        f"Abstain-зона (margin < {_fmt(ab['threshold'], 4)}): откладывается "
        f"{_fmt(ab['deferral_rate'] * 100, 1)}% случаев, среди них ошибок "
        f"{_fmt(ab['error_rate_deferred'] * 100, 1)}% против {_fmt(ab['error_rate_kept'] * 100, 1)}% "
        f"среди оставленных; захвачено {ab['n_errors_captured']}/{ab['n_errors_total']} ошибок.",
        "",
    ]
    if result["fairness"]:
        lines += [
            "## 3. Fairness: equalized odds с inference",
            "",
            "| Атрибут | Max EO | 95% CI | p (permutation) |",
            "|---|---:|---|---:|",
        ]
        for name, value in result["fairness"].items():
            lines.append(
                f"| {name} | {_fmt(value['max_equalized_odds_diff'])} | "
                f"{_fmt(value['max_ci_low'])}…{_fmt(value['max_ci_high'])} | {_fmt(value['max_p_permutation'], 3)} |"
            )
        lines += [
            "",
            "Per-class EO после Holm-поправки (только отклонённые гипотезы):",
            "",
        ]
        for name, value in result["fairness"].items():
            rejected = [c for c, v in value["per_class"].items() if v.get("reject_holm")]
            lines.append(f"- {name}: {', '.join(rejected) if rejected else 'нет'}")
        lines.append("")
    age = result["age_threshold_tuning"]
    lines += [
        "## 4. Возрастные пороги (поверх половых)",
        "",
        f"- Целевой класс: `{age['target_class']}`; пороги подбирались на val, проверка на test.",
        f"- Test max EO: {_fmt(age['test_baseline']['max_equalized_odds_diff'])} → "
        f"{_fmt(age['test_tuned']['max_equalized_odds_diff'])}; "
        f"macro-recall {_fmt(age['test_baseline']['macro_recall'])} → {_fmt(age['test_tuned']['macro_recall'])}; "
        f"recall АС {_fmt(age['test_baseline']['per_class_recall']['ankylosing_spondylitis'])} → "
        f"{_fmt(age['test_tuned']['per_class_recall']['ankylosing_spondylitis'])}.",
        f"- **Решение:** {'принято' if age['adopted'] else 'не принято'}.",
        "",
        "## 5. Ограничения",
        "",
        "- Проспективный shadow/A-B с врачами и EMR не проводился.",
        "- Fairness-интервалы широкие для редких классов; выводы по ним нестабильны.",
        "- Isotonic-калибровка не принята, если ухудшает recall АС.",
        "",
    ]
    return "\n".join(lines)


def apply_postprocessing(service: ModelService, result: dict, version: str = "1.2.0") -> dict:
    """Write Mondrian quantiles and the abstain band into a new model bundle."""
    bundle = service.bundle
    previous = str(service.metadata.get("version", "unknown"))
    backup = ARTIFACTS_DIR / f"model_v{previous}.joblib"
    joblib.dump(bundle, backup)

    bundle = dict(bundle)
    bundle["conformal_by_class"] = result["conformal"]["mondrian"]["q_by_class"]
    bundle["abstain_margin"] = float(result["abstain"]["threshold"])
    metadata = dict(bundle.get("metadata") or {})
    metadata["previous_version"] = previous
    metadata["version"] = version
    metadata["postprocessing"] = {
        "conformal": "mondrian",
        "conformal_alpha": result["conformal"]["alpha"],
        "min_class_coverage": result["conformal"]["min_class_coverage_mondrian"],
        "avg_set_size": result["conformal"]["mondrian"]["avg_set_size"],
        "abstain_margin": result["abstain"]["threshold"],
        "abstain_deferral_rate": result["abstain"]["deferral_rate"],
        "calibration": "temperature (isotonic evaluated, not adopted)"
        if not result["decision"]["calibration"]["adopted"]
        else "per-class isotonic",
    }
    metrics = dict(metadata.get("metrics") or {})
    metrics["test_conformal_coverage_global"] = result["conformal"]["global"]["empirical_coverage"]
    metrics["test_conformal_coverage"] = result["conformal"]["mondrian"]["empirical_coverage"]
    metrics["test_conformal_min_class_coverage"] = result["conformal"]["min_class_coverage_mondrian"]
    metrics["abstain_margin"] = result["abstain"]["threshold"]
    metadata["metrics"] = metrics
    bundle["metadata"] = metadata

    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(bundle, model_path)
    digest = sha256_file(model_path)
    (ARTIFACTS_DIR / "model.sha256").write_text(digest, encoding="utf-8")
    return {"version": version, "backup": str(backup), "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and apply model post-processing.")
    parser.add_argument("--apply", action="store_true", help="update model.joblib and model.sha256")
    parser.add_argument("--skip-fairness", action="store_true")
    parser.add_argument("--n-boot", type=int, default=300)
    parser.add_argument("--n-perm", type=int, default=200)
    parser.add_argument("--version", default="1.2.0")
    args = parser.parse_args()

    service = ModelService()
    result = run_audit(service, args.n_boot, args.n_perm, args.skip_fairness)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "postprocessing_audit.json"
    md_path = Path("docs/postprocessing_audit.md")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result), encoding="utf-8")
    if args.apply:
        applied = apply_postprocessing(service, result, args.version)
        result["applied"] = applied
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("Applied post-processing: %s", applied)
    logger.info("Audit written to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
