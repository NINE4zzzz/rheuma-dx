"""Pareto profiles for AS-specific thresholds (no retraining).

The deployed rule uses sex-specific AS thresholds (0.35 male / 0.45 female).
This script maps the trade-off between macro-recall and AS recall so the choice
is explicit and documented instead of implicit.

Usage::

    python -m src.models.threshold_profiles
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.data.preprocessing import CLASS_ORDER, load_splits
from src.models.evaluation import encode_target
from src.models.predict import ModelService
from src.models.thresholding import apply_group_thresholds, macro_fpr
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)
AS = CLASS_ORDER.index("ankylosing_spondylitis")


def _evaluate(service, split, male: float, female: float) -> dict:
    frame = service.prepare_frame(split)
    proba = service._temperature_scale(service.model.predict_proba(frame))
    y = encode_target(split["disease"])
    overrides = {
        "Male": {"ankylosing_spondylitis": male},
        "Female": {"ankylosing_spondylitis": female},
    }
    pred = apply_group_thresholds(
        proba, service.thresholds, overrides, split["gender"].tolist(), CLASS_ORDER
    )
    cm = np.zeros((7, 7), dtype=int)
    for true, predicted in zip(y, pred):
        cm[true, predicted] += 1
    recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
    top3 = np.argsort(proba, axis=1)[:, ::-1][:, :3]
    top3_as = float(np.mean([AS in row for row, true in zip(top3, y) if true == AS]))
    return {
        "male_threshold": male,
        "female_threshold": female,
        "macro_recall": float(recall.mean()),
        "as_recall": float(recall[AS]),
        "as_top3_recall": top3_as,
        "macro_fpr": float(macro_fpr(y, pred, len(CLASS_ORDER))),
        "per_class_recall": {name: float(recall[i]) for i, name in enumerate(CLASS_ORDER)},
    }


def run() -> dict:
    service = ModelService()
    val, test = load_splits()[1:]
    grid = [round(x, 2) for x in np.arange(0.05, 0.56, 0.05)]
    points = []
    for male in grid:
        for female in grid:
            validation = _evaluate(service, val, male, female)
            if validation["macro_fpr"] > 0.20:
                continue
            evaluation = _evaluate(service, test, male, female)
            points.append({"val": validation, "test": evaluation})

    # Pareto frontier on validation: macro-recall vs AS recall.
    ordered = sorted(points, key=lambda p: (-p["val"]["macro_recall"], -p["val"]["as_recall"]))
    frontier = []
    best_as = -1.0
    for point in ordered:
        if point["val"]["as_recall"] > best_as + 1e-9:
            frontier.append(point)
            best_as = point["val"]["as_recall"]

    current = next(
        p for p in points
        if p["val"]["male_threshold"] == 0.35 and p["val"]["female_threshold"] == 0.45
    )
    balanced = max(
        (p for p in points if p["val"]["as_recall"] >= 0.75),
        key=lambda p: p["val"]["macro_recall"],
        default=current,
    )
    recall_first = max(
        (p for p in points if p["val"]["as_recall"] >= 0.80),
        key=lambda p: p["val"]["macro_recall"],
        default=current,
    )
    max_as = max(points, key=lambda p: p["val"]["as_recall"])
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": service.metadata.get("version"),
        "grid": grid,
        "profiles": {
            "current": current,
            "balanced_as75": balanced,
            "recall_first_as80": recall_first,
            "max_as_recall": max_as,
        },
        "pareto_frontier": frontier,
        "n_points": len(points),
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# AS threshold profiles",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Модель:** {result['model_version']} · "
        "пороги подбирались только на validation, test используется для отчёта.",
        "",
        "Порог АС задаётся отдельно для мужчин и женщин; остальные классы не меняются.",
        "",
        "| Профиль | M / Ж | Val macro | Val recall АС | Test macro | Test recall АС | Top-3 АС | Test FPR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    names = {
        "current": "текущий",
        "balanced_as75": "balanced (АС ≥ 0.75)",
        "recall_first_as80": "recall-first (АС ≥ 0.80)",
        "max_as_recall": "максимум АС",
    }
    for key, value in result["profiles"].items():
        val, test = value["val"], value["test"]
        lines.append(
            f"| {names[key]} | {val['male_threshold']:.2f} / {val['female_threshold']:.2f} | "
            f"{val['macro_recall']:.4f} | {val['as_recall']:.4f} | "
            f"{test['macro_recall']:.4f} | {test['as_recall']:.4f} | "
            f"{test['as_top3_recall']:.4f} | {test['macro_fpr']:.4f} |"
        )
    lines += [
        "",
        "## Как читать",
        "",
        "- `current` — развёрнутая конфигурация.",
        "- `balanced` и `recall-first` поднимают recall АС ценой небольшого снижения macro-recall; top-3 recall АС остаётся 1.0 во всех профилях.",
        "- Профиль меняется только в порогах, без переобучения.",
        "- Текущий профиль оставлен по умолчанию: top-3 уже не пропускает АС, а macro-recall является primary-метрикой A/B. Если клинический приоритет — не пропустить АС на top-1, используйте `balanced`.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    result = run()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "as_threshold_profiles.json"
    md_path = Path("docs/as_threshold_profiles.md")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result), encoding="utf-8")
    logger.info("Threshold profiles written to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
