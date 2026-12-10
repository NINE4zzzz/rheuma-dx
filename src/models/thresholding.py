"""Cost-sensitive decision thresholds for the 7-class problem.

The decision rule is: a class is a *candidate* when its probability exceeds its
class threshold; among candidates the most probable class wins.  When no class
passes its threshold the plain argmax is used, so a threshold of 1.01 recovers
the default behaviour.  Thresholds are tuned on the validation split only.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix

from src.data.preprocessing import CLASS_ORDER

DEFAULT_THRESHOLD = 1.01
GRID = [round(x, 2) for x in np.arange(0.05, 0.95, 0.05)] + [DEFAULT_THRESHOLD]


def apply_thresholds(
    proba: np.ndarray, thresholds: dict[str, float], class_names: list[str] | None = None
) -> np.ndarray:
    """Return class indices using per-class candidate thresholds."""
    class_names = class_names or CLASS_ORDER
    proba = np.asarray(proba)
    thr = np.array([thresholds.get(c, DEFAULT_THRESHOLD) for c in class_names])
    mask = proba >= thr
    has_candidate = mask.any(axis=1)
    candidate_scores = np.where(mask, proba, -1.0)
    pred = candidate_scores.argmax(axis=1)
    pred[~has_candidate] = proba[~has_candidate].argmax(axis=1)
    return pred


def apply_group_thresholds(
    proba: np.ndarray,
    thresholds: dict[str, float],
    group_overrides: dict[str, dict[str, float]] | None,
    group_values: list[str] | None,
    class_names: list[str] | None = None,
) -> np.ndarray:
    """Apply per-row threshold overrides for a sensitive group (e.g. sex).

    ``group_overrides`` maps group value -> {class: threshold}; rows whose group
    has no override use the global thresholds.  Used for equalized-odds
    post-processing experiments.
    """
    class_names = class_names or CLASS_ORDER
    proba = np.asarray(proba)
    thr = np.tile(
        np.array([thresholds.get(c, DEFAULT_THRESHOLD) for c in class_names]),
        (len(proba), 1),
    )
    if group_overrides and group_values is not None:
        group_array = np.asarray(group_values)
        for group, class_map in group_overrides.items():
            group_mask = group_array == group
            if not group_mask.any():
                continue
            for cls, value in class_map.items():
                thr[group_mask, class_names.index(cls)] = value
    candidate_mask = proba >= thr
    has_candidate = candidate_mask.any(axis=1)
    scores = np.where(candidate_mask, proba, -1.0)
    pred = scores.argmax(axis=1)
    pred[~has_candidate] = proba[~has_candidate].argmax(axis=1)
    return pred


def macro_fpr(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int = 7) -> float:
    """Macro one-vs-rest false-positive rate."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    fprs = []
    for i in range(n_classes):
        fp = cm[:, i].sum() - cm[i, i]
        tn = len(y_true) - cm[i, :].sum() - fp
        fprs.append(fp / (fp + tn) if (fp + tn) else 0.0)
    return float(np.mean(fprs))


def tune_thresholds(
    y_true: np.ndarray,
    proba: np.ndarray,
    class_names: list[str] | None = None,
    max_fpr: float = 0.20,
    passes: int = 2,
    min_recall_floor: float | None = None,
    floor_weight: float = 1.0,
) -> dict:
    """Coordinate-search thresholds that maximise macro-recall under an FPR cap.

    When ``min_recall_floor`` is set, classes below the floor are penalised, which
    trades a little mean recall for a fairer worst-class recall.
    """
    class_names = class_names or CLASS_ORDER
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)
    thresholds = {c: DEFAULT_THRESHOLD for c in class_names}

    def score(th: dict[str, float]) -> tuple[float, dict]:
        pred = apply_thresholds(proba, th, class_names)
        cm = confusion_matrix(y_true, pred, labels=list(range(len(class_names))))
        recall = np.diag(cm) / np.clip(cm.sum(axis=1), 1, None)
        fpr = macro_fpr(y_true, pred, len(class_names))
        objective = float(recall.mean()) - 5.0 * max(0.0, fpr - max_fpr)
        if min_recall_floor is not None:
            objective -= floor_weight * float(np.sum(np.maximum(0.0, min_recall_floor - recall)))
        return objective, {
            "macro_recall": float(recall.mean()),
            "min_class_recall": float(recall.min()),
            "macro_fpr": float(fpr),
            "per_class_recall": {c: float(recall[i]) for i, c in enumerate(class_names)},
        }

    best_score, best_metrics = score(thresholds)
    for _ in range(passes):
        improved = False
        for name in class_names:
            for value in GRID:
                if value == thresholds[name]:
                    continue
                trial = {**thresholds, name: value}
                trial_score, trial_metrics = score(trial)
                if trial_score > best_score + 1e-9:
                    best_score, best_metrics, thresholds = trial_score, trial_metrics, trial
                    improved = True
        if not improved:
            break
    return {
        "thresholds": thresholds,
        "val_metrics": best_metrics,
        "objective": best_score,
        "max_fpr_constraint": max_fpr,
    }
