"""Trust audit: circularity ablation, near-duplicate leakage and robustness.

Answers three questions without a full retraining cycle:

1. How much of the performance survives without antibody features (a proxy for
   circular labelling)?
2. Are there near-duplicate rows shared between train and test?
3. How stable are predictions under noise and missingness?

Usage::

    python -m src.models.trust_audit
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data.preprocessing import CLASS_ORDER, load_splits
from src.models.ab_test import label_metrics
from src.models.evaluation import encode_target
from src.models.predict import ModelService
from src.utils.io import ARTIFACTS_DIR
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
AS = CLASS_ORDER.index("ankylosing_spondylitis")
BINARY = ["hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"]
ENA = BINARY
IMMUNOLOGY = ENA + ["rf", "anti_ccp", "autoantibody_burden", "rf_ccp_ratio"]
INFLAMMATION = [
    "age", "gender_male", "esr", "crp", "c3", "c4", "age_group",
    "crp_esr_ratio", "inflammation_index", "complement_ratio", "n_missing",
]


def feature_sets(full: list[str]) -> dict[str, list[str]]:
    return {
        "full": list(full),
        "no_ena_antibodies": [f for f in full if f not in ENA],
        "no_immunology": [f for f in full if f not in IMMUNOLOGY],
        "inflammation_only": [f for f in full if f in INFLAMMATION],
    }


def _metrics(proba: np.ndarray, y: np.ndarray) -> dict:
    pred = proba.argmax(axis=1)
    top3 = [list(row) for row in np.argsort(proba, axis=1)[:, ::-1][:, :3]]
    return label_metrics(y, pred, top3)


def circularity_ablation(service: ModelService, train, val, test) -> dict:
    y_train = encode_target(train["disease"])
    y_val = encode_target(val["disease"])
    y_test = encode_target(test["disease"])
    out: dict[str, dict] = {}
    for name, features in feature_sets(service.feature_names).items():
        model = clone(service.model)
        model.fit(train[features], y_train)
        val_proba = model.predict_proba(val[features])
        test_proba = model.predict_proba(test[features])
        out[name] = {
            "n_features": len(features),
            "val": _metrics(val_proba, y_val),
            "test": _metrics(test_proba, y_test),
        }
    full = out["full"]["test"]
    for name, value in out.items():
        value["test"]["macro_recall_drop_vs_full"] = full["macro_recall"] - value["test"]["macro_recall"]
        value["test"]["as_recall_drop_vs_full"] = full["per_class"]["ankylosing_spondylitis"]["recall"] - value["test"]["per_class"]["ankylosing_spondylitis"]["recall"]
    return out


def near_duplicate_report(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> dict:
    raw = ["age", "gender", "esr", "crp", "rf", "anti_ccp", *BINARY, "c3", "c4"]
    columns = [c for c in raw if c in train.columns]

    def signatures(frame: pd.DataFrame) -> set[str]:
        rounded = frame[columns].copy()
        for column in rounded.columns:
            if pd.api.types.is_numeric_dtype(rounded[column]):
                rounded[column] = rounded[column].round(1)
        return set(rounded.apply(lambda row: "|".join(map(str, row)), axis=1))

    train_sig, val_sig, test_sig = signatures(train), signatures(val), signatures(test)
    return {
        "columns": columns,
        "train_unique": len(train_sig),
        "val_unique": len(val_sig),
        "test_unique": len(test_sig),
        "test_rows_with_train_duplicate": len(test_sig & train_sig),
        "val_rows_with_train_duplicate": len(val_sig & train_sig),
        "test_duplicate_rate": len(test_sig & train_sig) / max(len(test), 1),
    }


def robustness_report(service: ModelService, test: pd.DataFrame, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    y = encode_target(test["disease"])
    frame = service.prepare_frame(test)
    numeric = [c for c in service.feature_names if c not in BINARY and c != "age_group"]

    def evaluate(name: str, data: pd.DataFrame) -> dict:
        rows = service.predict_frame(data, explain=False)
        pred = np.array([CLASS_ORDER.index(row["triage_class"]) for row in rows])
        top3 = [[CLASS_ORDER.index(item["class_id"]) for item in row["top3"]] for row in rows]
        metrics = label_metrics(y, pred, top3)
        return {"name": name, "macro_recall": metrics["macro_recall"], "as_recall": metrics["per_class"]["ankylosing_spondylitis"]["recall"], "top3_hit_rate": metrics["top3_hit_rate"], "macro_fpr": metrics["macro_fpr_ovr"]}

    out = {"clean": evaluate("clean", frame)}
    for level in (0.01, 0.05):
        noisy = frame.copy()
        for column in numeric:
            std = noisy[column].std(skipna=True)
            noisy[column] = noisy[column] + rng.normal(0, level * (std if std else 1.0), len(noisy))
        out[f"noise_{level}"] = evaluate(f"noise_{level}", noisy)
    for level in (0.10, 0.25):
        masked = frame.copy()
        for column in numeric:
            observed = masked[column].notna()
            drop = observed & (rng.random(len(masked)) < level)
            masked.loc[drop, column] = np.nan
        out[f"missing_{level}"] = evaluate(f"missing_{level}", masked)
    clean = out["clean"]
    for key, value in out.items():
        value["macro_recall_delta"] = value["macro_recall"] - clean["macro_recall"]
        value["as_recall_delta"] = value["as_recall"] - clean["as_recall"]
    return out


def run() -> dict:
    set_seed()
    service = ModelService()
    train, val, test = load_splits()
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_version": service.metadata.get("version"),
        "n_train": len(train),
        "n_val": len(val),
        "n_test": len(test),
        "circularity_ablation": circularity_ablation(service, train, val, test),
        "near_duplicates": near_duplicate_report(train, val, test),
        "robustness": robustness_report(service, test),
        "external_validation": {
            "performed": False,
            "reason": "No second-centre dataset is available in this environment; temporal metadata is absent from the public file.",
        },
    }
    return result


def render_markdown(result: dict) -> str:
    lines = [
        "# Trust audit",
        "",
        f"**Дата:** {result['generated_at'][:19]} UTC · **Модель:** {result['model_version']} · "
        f"**train/val/test:** {result['n_train']}/{result['n_val']}/{result['n_test']}",
        "",
        "## 1. Циркулярность: ablation антительных признаков",
        "",
        "| Набор | Признаков | Test macro-recall | Δ к full | Test recall АС | Δ АС |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, value in result["circularity_ablation"].items():
        test = value["test"]
        lines.append(
            f"| {name} | {value['n_features']} | {test['macro_recall']:.4f} | "
            f"{test['macro_recall_drop_vs_full']:+.4f} | "
            f"{test['per_class']['ankylosing_spondylitis']['recall']:.4f} | "
            f"{test['as_recall_drop_vs_full']:+.4f} |"
        )
    dup = result["near_duplicates"]
    lines += [
        "",
        "## 2. Утечка почти-дубликатов",
        "",
        f"- Уникальных сигнатур: train {dup['train_unique']}, val {dup['val_unique']}, test {dup['test_unique']}.",
        f"- Test-строк с сигнатурой из train: **{dup['test_rows_with_train_duplicate']}** "
        f"({dup['test_duplicate_rate'] * 100:.1f}%).",
        f"- Val-строк с сигнатурой из train: **{dup['val_rows_with_train_duplicate']}**.",
        "",
        "## 3. Робастность",
        "",
        "| Сценарий | Macro-recall | Δ | Recall АС | Δ АС | Top-3 | Macro-FPR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, value in result["robustness"].items():
        lines.append(
            f"| {name} | {value['macro_recall']:.4f} | {value['macro_recall_delta']:+.4f} | "
            f"{value['as_recall']:.4f} | {value['as_recall_delta']:+.4f} | "
            f"{value['top3_hit_rate']:.4f} | {value['macro_fpr']:.4f} |"
        )
    ext = result["external_validation"]
    lines += [
        "",
        "## 4. Внешняя валидация",
        "",
        f"- Выполнена: **{'да' if ext['performed'] else 'нет'}**. {ext['reason']}",
        "",
        "## 5. Интерпретация",
        "",
        "- Если `no_immunology` сохраняет высокий recall, часть качества объясняется не антителами, а воспалительными маркерами и демографией.",
        "- Если ablation резко падает, модель сильно опирается на иммунологические признаки, и риск циркулярности остаётся высоким.",
        "- Рост доли near-duplicates между train и test указывает на оптимистичное смещение метрик.",
        "- Деградация под шумом/пропусками показывает запас устойчивости перед реальными лабораторными вариациями.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    result = run()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = ARTIFACTS_DIR / "trust_audit.json"
    md_path = Path("docs/trust_audit.md")
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(render_markdown(result), encoding="utf-8")
    logger.info("Trust audit written to %s and %s", json_path, md_path)


if __name__ == "__main__":
    main()
