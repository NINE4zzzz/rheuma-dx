"""Shared evaluation helpers for all model stages.

All labels are integer-encoded with :data:`CLASS_ORDER` as the fixed mapping so
that probability columns always have the same meaning across models, SQL layers
and the API.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    roc_auc_score,
)

from src.data.preprocessing import CLASS_DISPLAY, CLASS_ORDER
from src.utils.io import METRICS_PATH, load_json, save_json

CLASS_TO_INDEX = {c: i for i, c in enumerate(CLASS_ORDER)}
INDEX_TO_CLASS = {i: c for c, i in CLASS_TO_INDEX.items()}


def encode_target(y: pd.Series) -> np.ndarray:
    """Map canonical class ids to 0..6."""
    return y.map(CLASS_TO_INDEX).astype(int).to_numpy()


def decode_target(y: np.ndarray) -> list[str]:
    """Map 0..6 back to canonical class ids."""
    return [INDEX_TO_CLASS[int(i)] for i in y]


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
    class_names: list[str] | None = None,
) -> dict:
    """Compute classification metrics, including one-vs-rest FPR and AUC."""
    class_names = class_names or CLASS_ORDER
    labels = list(range(len(class_names)))
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    out: dict = {
        "n_samples": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "macro_f1": float(f.mean()),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(s[i]),
            }
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": cm.tolist(),
    }
    if y_proba is not None:
        fprs, tprs, aucs, aps = [], [], [], []
        top3 = np.argsort(y_proba, axis=1)[:, ::-1][:, :3]
        top3_hits = {}
        for i, name in enumerate(class_names):
            binary = y_true == i
            fp = int(((y_pred == i) & ~binary).sum())
            tn = int(((y_pred != i) & ~binary).sum())
            fpr = fp / (fp + tn) if (fp + tn) else float("nan")
            fprs.append(fpr)
            tprs.append(float(r[i]))
            aucs.append(float(roc_auc_score(binary, y_proba[:, i])))
            aps.append(float(average_precision_score(binary, y_proba[:, i])))
            hit = float((top3[binary] == i).any(axis=1).mean()) if binary.any() else 0.0
            top3_hits[name] = hit
            out["per_class"][name].update(
                {"fpr_ovr": fpr, "roc_auc_ovr": aucs[-1], "pr_auc": aps[-1], "top3_recall": hit}
            )
        out["macro_fpr_ovr"] = float(np.nanmean(fprs))
        out["control_fpr"] = out["per_class"].get("control", {}).get("fpr_ovr")
        out["macro_tpr_ovr"] = float(np.mean(tprs))
        out["macro_top3_recall"] = float(np.mean(list(top3_hits.values())))
        out["roc_auc_ovr_macro"] = float(np.mean(aucs))
        out["pr_auc_macro"] = float(np.mean(aps))
        out["log_loss"] = float(log_loss(y_true, np.clip(y_proba, 1e-12, 1 - 1e-12)))
    return out


def equalized_odds(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    groups: pd.Series,
    class_names: list[str] | None = None,
) -> dict:
    """Macro equalized-odds difference across sensitive groups.

    For every class the true-positive rate and false-positive rate are computed
    per group; the reported difference is the maximum pairwise gap across
    groups, averaged over classes (``macro``) and the worst class (``max``).
    """
    class_names = class_names or CLASS_ORDER
    groups = pd.Series(groups).reset_index(drop=True)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    unique_groups = [g for g in groups.unique() if pd.notna(g)]
    per_class: dict[str, dict] = {}
    for idx, name in enumerate(class_names):
        tpr, fpr = {}, {}
        for g in unique_groups:
            mask = (groups == g).to_numpy()
            if mask.sum() == 0:
                continue
            yt, yp = y_true[mask] == idx, y_pred[mask] == idx
            pos, neg = yt.sum(), (~yt).sum()
            tpr[str(g)] = float((yt & yp).sum() / pos) if pos else float("nan")
            fpr[str(g)] = float((~yt & yp).sum() / neg) if neg else float("nan")
        tpr_gap = _max_gap(tpr)
        fpr_gap = _max_gap(fpr)
        per_class[name] = {
            "tpr_by_group": tpr,
            "fpr_by_group": fpr,
            "tpr_gap": tpr_gap,
            "fpr_gap": fpr_gap,
            "equalized_odds_diff": max(tpr_gap, fpr_gap),
        }
    eo = [v["equalized_odds_diff"] for v in per_class.values()]
    return {
        "groups": [str(g) for g in unique_groups],
        "per_class": per_class,
        "macro_equalized_odds_diff": float(np.mean(eo)),
        "max_equalized_odds_diff": float(np.max(eo)),
    }


def _max_gap(values: dict[str, float]) -> float:
    vals = [v for v in values.values() if not np.isnan(v)]
    if len(vals) < 2:
        return 0.0
    return float(max(vals) - min(vals))


def latency_stats(fn: Callable[[], object], n_runs: int = 200, warmup: int = 10) -> dict:
    """Measure latency of ``fn`` in milliseconds (p50/p95/p99)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(n_runs):
        start = time.perf_counter()
        fn()
        times.append((time.perf_counter() - start) * 1000.0)
    arr = np.asarray(times)
    return {
        "n_runs": n_runs,
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
    }


def update_metrics(key: str, payload: dict, path: str | Path = METRICS_PATH) -> dict:
    """Merge ``payload`` into ``artifacts/metrics.json`` under ``key``."""
    path = Path(path)
    metrics = load_json(path) if path.exists() else {}
    metrics[key] = payload
    save_json(metrics, path)
    return metrics


def plot_confusion_matrix(
    cm: list[list[int]], class_names: list[str], path: str | Path, title: str = "Confusion matrix"
) -> None:
    """Save a normalised + raw confusion-matrix heatmap."""
    arr = np.asarray(cm, dtype=float)
    norm = arr / np.clip(arr.sum(axis=1, keepdims=True), 1, None)
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(class_names)), [CLASS_DISPLAY.get(c, c) for c in class_names], rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), [CLASS_DISPLAY.get(c, c) for c in class_names])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(
                j,
                i,
                f"{int(arr[i, j])}\n{norm[i, j]:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if norm[i, j] > 0.55 else "black",
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Row-normalised share")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_model_comparison(
    results: pd.DataFrame,
    path: str | Path,
    f1_col: str = "macro_f1",
    recall_col: str = "macro_recall",
    label_col: str = "model",
) -> None:
    """Grouped bar chart of macro-F1 / macro-recall across models."""
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results))
    width = 0.38
    ax.bar(x - width / 2, results[f1_col], width, label="Macro-F1")
    ax.bar(x + width / 2, results[recall_col], width, label="Macro-recall")
    ax.set_xticks(x, results[label_col], rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the validation split")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
