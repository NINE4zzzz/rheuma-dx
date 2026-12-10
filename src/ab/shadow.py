"""Shadow-mode A/B harness: paired champion/challenger scoring and analysis.

The deployed model keeps serving the clinician; the shadow copy scores the same
encounter with the competing model and stores both outputs.  Outcomes are joined
later from the EMR, so the analysis never exposes the challenger to a patient.

Usage::

    python -m src.ab.shadow --simulate            # replay the test split
    python -m src.ab.shadow --analyze-only        # re-analyse logged pairs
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
from sqlalchemy import text

from src.ab.sequential import mcnemar_exact, simulate_sequential
from src.data.load_raw import get_engine
from src.data.preprocessing import CLASS_ORDER, load_splits
from src.models.predict import ModelService, urgency_reason
from src.models.thresholding import macro_fpr
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)
SQL_PATH = Path(__file__).resolve().parents[2] / "sql" / "migrations" / "0001_shadow_predictions.sql"


def _as_list(value) -> list:
    if isinstance(value, list):
        return value
    try:
        return json.loads(value)
    except (TypeError, json.JSONDecodeError):
        return []


class ShadowLogger:
    """Persist paired predictions and later-confirmed outcomes."""

    def __init__(self, engine) -> None:
        self.engine = engine

    def ensure_schema(self) -> None:
        sql = SQL_PATH.read_text(encoding="utf-8")
        with self.engine.begin() as conn:
            for statement in sql.split(";"):
                if statement.strip():
                    conn.execute(text(statement))

    def log_pair(self, pair: dict) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    INSERT INTO shadow.prediction_pairs (
                        event_id, patient_id, champion_class, challenger_class,
                        champion_top3, challenger_top3, champion_probability,
                        challenger_probability, champion_urgent, challenger_urgent,
                        true_class, metadata
                    ) VALUES (
                        :event_id, :patient_id, :champion_class, :challenger_class,
                        CAST(:champion_top3 AS jsonb), CAST(:challenger_top3 AS jsonb),
                        :champion_probability, :challenger_probability,
                        :champion_urgent, :challenger_urgent, :true_class,
                        CAST(:metadata AS jsonb)
                    )
                    ON CONFLICT (event_id) DO UPDATE SET
                        champion_class = EXCLUDED.champion_class,
                        challenger_class = EXCLUDED.challenger_class,
                        champion_top3 = EXCLUDED.champion_top3,
                        challenger_top3 = EXCLUDED.challenger_top3,
                        champion_probability = EXCLUDED.champion_probability,
                        challenger_probability = EXCLUDED.challenger_probability,
                        champion_urgent = EXCLUDED.champion_urgent,
                        challenger_urgent = EXCLUDED.challenger_urgent,
                        true_class = COALESCE(shadow.prediction_pairs.true_class, EXCLUDED.true_class),
                        metadata = EXCLUDED.metadata
                    """
                ),
                {
                    **pair,
                    "champion_top3": json.dumps(pair["champion_top3"]),
                    "challenger_top3": json.dumps(pair["challenger_top3"]),
                    "metadata": json.dumps(pair.get("metadata") or {}),
                    "true_class": pair.get("true_class"),
                },
            )

    def record_outcome(self, event_id: str, true_class: str) -> None:
        with self.engine.begin() as conn:
            conn.execute(
                text(
                    """
                    UPDATE shadow.prediction_pairs
                    SET true_class = :true_class, outcome_recorded_at = now()
                    WHERE event_id = :event_id
                    """
                ),
                {"event_id": event_id, "true_class": true_class},
            )

    def load_pairs(self, only_labeled: bool = True) -> pd.DataFrame:
        query = "SELECT * FROM shadow.prediction_pairs"
        if only_labeled:
            query += " WHERE true_class IS NOT NULL"
        with self.engine.connect() as conn:
            return pd.read_sql(text(query), conn)


class ShadowScorer:
    """Score one frame with both models without exposing the challenger."""

    def __init__(self, challenger: ModelService | None = None) -> None:
        self.challenger = challenger or ModelService()
        self.champion = joblib.load(ARTIFACTS_DIR / "baseline_logreg.joblib")
        self.champion_classes = [CLASS_ORDER[int(c)] for c in self.champion.classes_]

    def score_frame(
        self,
        frame: pd.DataFrame,
        patient_ids: list[str],
        true_classes: list[str] | None = None,
        event_prefix: str = "shadow",
    ) -> list[dict]:
        frame = self.challenger.prepare_frame(frame)
        champion_proba = np.asarray(self.champion.predict_proba(frame))
        champion_order = np.argsort(champion_proba, axis=1)[:, ::-1]
        champion_pred_idx = champion_proba.argmax(axis=1)
        challenger_rows = self.challenger.predict_frame(frame, explain=False)
        pairs = []
        for i, patient_id in enumerate(patient_ids):
            champion_pred = self.champion_classes[champion_pred_idx[i]]
            champion_top3 = [self.champion_classes[j] for j in champion_order[i, :3]]
            urgent, reason = urgency_reason(champion_pred, champion_proba[i], self.champion_classes)
            challenger = challenger_rows[i]
            pairs.append(
                {
                    "event_id": f"{event_prefix}-{patient_id}",
                    "patient_id": str(patient_id),
                    "champion_class": champion_pred,
                    "challenger_class": challenger["triage_class"],
                    "champion_top3": champion_top3,
                    "challenger_top3": [item["class_id"] for item in challenger["top3"]],
                    "champion_probability": float(champion_proba[i].max()),
                    "challenger_probability": float(challenger["probability"]),
                    "champion_urgent": bool(urgent),
                    "challenger_urgent": bool(challenger["urgent"]),
                    "true_class": true_classes[i] if true_classes is not None else None,
                    "metadata": {
                        "champion_urgent_reason": reason,
                        "challenger_model_version": challenger.get("model_version"),
                    },
                }
            )
        return pairs


def _label_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    cm = confusion_matrix(y, pred, labels=list(range(len(CLASS_ORDER))))
    recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
    precision = np.diag(cm) / np.clip(cm.sum(axis=0), 1, None)
    return {
        "macro_recall": float(recall.mean()),
        "macro_f1": float(
            np.mean(
                np.divide(
                    2 * precision * recall,
                    precision + recall,
                    out=np.zeros_like(recall),
                    where=(precision + recall) > 0,
                )
            )
        ),
        "macro_fpr": float(macro_fpr(y, pred, len(CLASS_ORDER))),
        "per_class_recall": {name: float(recall[i]) for i, name in enumerate(CLASS_ORDER)},
    }


def analyze_pairs(pairs: pd.DataFrame) -> dict:
    """Paired analysis of logged shadow predictions."""
    if pairs.empty:
        return {"n": 0, "error": "no labeled pairs"}
    pairs = pairs[pairs["true_class"].isin(CLASS_ORDER)].copy()
    y = np.array([CLASS_ORDER.index(value) for value in pairs["true_class"]])
    champion_idx = np.array([CLASS_ORDER.index(value) for value in pairs["champion_class"]])
    challenger_idx = np.array([CLASS_ORDER.index(value) for value in pairs["challenger_class"]])
    champion_correct = champion_idx == y
    challenger_correct = challenger_idx == y

    champion_top3 = np.array(
        [true in _as_list(row) for true, row in zip(pairs["true_class"], pairs["champion_top3"])]
    )
    challenger_top3 = np.array(
        [true in _as_list(row) for true, row in zip(pairs["true_class"], pairs["challenger_top3"])]
    )

    champion_metrics = _label_metrics(y, champion_idx)
    challenger_metrics = _label_metrics(y, challenger_idx)
    return {
        "n": int(len(y)),
        "champion": {**champion_metrics, "top3_hit_rate": float(champion_top3.mean())},
        "challenger": {**challenger_metrics, "top3_hit_rate": float(challenger_top3.mean())},
        "delta_macro_recall": challenger_metrics["macro_recall"] - champion_metrics["macro_recall"],
        "mcnemar_top1": mcnemar_exact(
            int((champion_correct & ~challenger_correct).sum()),
            int((challenger_correct & ~champion_correct).sum()),
        ),
        "mcnemar_top3": mcnemar_exact(
            int((champion_top3 & ~challenger_top3).sum()),
            int((challenger_top3 & ~champion_top3).sum()),
        ),
        "sequential_top1": simulate_sequential(
            champion_correct.tolist(), challenger_correct.tolist()
        ),
        "sequential_top3": simulate_sequential(champion_top3.tolist(), challenger_top3.tolist()),
    }


def render_markdown(result: dict) -> str:
    lines = [
        "# Shadow A/B simulation",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Пар:** {result['analysis']['n']}",
        "",
        "| Модель | Macro-recall | Macro-F1 | Macro-FPR | Top-3 hit |",
        "|---|---:|---:|---:|---:|",
    ]
    for role in ("champion", "challenger"):
        m = result["analysis"][role]
        lines.append(
            f"| {role} | {m['macro_recall']:.4f} | {m['macro_f1']:.4f} | {m['macro_fpr']:.4f} | {m['top3_hit_rate']:.4f} |"
        )
    analysis = result["analysis"]
    lines += [
        "",
        f"- Δ macro-recall: **{analysis['delta_macro_recall'] * 100:+.2f} п.п.**",
        f"- McNemar top-1: p = {analysis['mcnemar_top1']['p_value']:.4g}",
        f"- McNemar top-3: p = {analysis['mcnemar_top3']['p_value']:.4g}",
        "",
        "## Последовательный анализ (O'Brien–Fleming)",
        "",
        "| Метрика | Информационная доля | McNemar p | Граница α | Решение |",
        "|---|---:|---:|---:|---|",
    ]
    for metric in ("sequential_top1", "sequential_top3"):
        for look in analysis[metric]["checkpoints"]:
            lines.append(
                f"| {metric} | {look['information_fraction']:.0%} | {look['p_value']:.4g} | "
                f"{look['alpha_spent']:.4f} | {'пересекает' if look['crosses_boundary'] else 'продолжить'} |"
            )
    lines += [
        "",
        f"**Итоговое решение симуляции:** {analysis['sequential_top1']['decision']}.",
        "",
        "> Это симуляция на тестовой выборке, а не проспективный A/B с врачами. "
        "Для реального решения нужны clinician acceptance и urgent precision.",
        "",
    ]
    return "\n".join(lines)


def simulate(limit: int | None = None, seed: int = 42, database_url: str | None = None) -> dict:
    engine = get_engine(database_url)
    logger_ = ShadowLogger(engine)
    logger_.ensure_schema()
    test = load_splits()[2]
    if limit:
        test = test.sample(n=min(limit, len(test)), random_state=seed)
    scorer = ShadowScorer()
    frame = scorer.challenger.prepare_frame(test)
    pairs = scorer.score_frame(
        frame,
        test["patient_id"].tolist(),
        test["disease"].tolist(),
        event_prefix="sim",
    )
    for pair in pairs:
        logger_.log_pair(pair)
    labeled = logger_.load_pairs(only_labeled=True)
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "simulation_on_test_split",
        "n_logged": len(pairs),
        "analysis": analyze_pairs(labeled),
    }
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    (ARTIFACTS_DIR / "shadow_ab_simulation.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
    )
    (Path("docs") / "shadow_ab_simulation.md").write_text(render_markdown(result), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Shadow A/B harness.")
    parser.add_argument("--simulate", action="store_true", help="replay the test split")
    parser.add_argument("--analyze-only", action="store_true", help="analyse existing pairs")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--database-url", default=None)
    args = parser.parse_args()
    if args.analyze_only:
        logger_ = ShadowLogger(get_engine(args.database_url))
        print(json.dumps(analyze_pairs(logger_.load_pairs()), ensure_ascii=False, indent=2, default=float))
    else:
        result = simulate(args.limit, args.seed, args.database_url)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()
