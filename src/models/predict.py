"""Model loading, integrity verification and inference.

The deployment artefact is a single joblib bundle::

    {
      "model": fitted estimator,
      "feature_names": [...],
      "class_order": [...],
      "thresholds": {class: threshold},
      "temperature": 1.0,
      "metadata": {version, trained_at, dataset_sha256, metrics, ...},
    }

A ``model.sha256`` sidecar is verified on load to detect corrupted artefacts.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.data.preprocessing import (
    BINARY_RAW,
    CLASS_DISPLAY,
    CLASS_ORDER,
    EXTENDED_FEATURES,
    MODEL_FEATURES,
    add_derived_features,
    add_interaction_features,
)
from src.models.thresholding import (
    DEFAULT_THRESHOLD,
    apply_group_thresholds,
    apply_thresholds,
)
from src.utils.io import MODEL_PATH
from src.utils.logging import get_logger

logger = get_logger(__name__)
URGENT_CLASSES = {"systemic_lupus_erythematosus", "reactive_arthritis"}
NUMERIC_FIELDS = ["age", "esr", "crp", "rf", "anti_ccp", "c3", "c4"]


def sha256_file(path: str | Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def raw_patient_to_frame(patient: dict[str, Any]) -> pd.DataFrame:
    """Convert one raw clinical record into the model feature frame."""
    gender = patient.get("gender")
    row: dict[str, Any] = {}
    for col in NUMERIC_FIELDS:
        value = patient.get(col)
        row[col] = float(value) if value is not None else np.nan
    row["gender_male"] = 1.0 if gender == "Male" else 0.0 if gender == "Female" else np.nan
    for col in BINARY_RAW:
        value = patient.get(col)
        row[col] = 1.0 if value == "Positive" else 0.0 if value == "Negative" else np.nan
    df = pd.DataFrame([row])
    df["age_group"] = pd.cut(df["age"], bins=[-1, 39, 64, 200], labels=[0, 1, 2]).astype(float)
    df = add_derived_features(df)
    df = add_interaction_features(df)
    return df.reindex(columns=EXTENDED_FEATURES)


def urgency_reason(
    pred_class: str, proba_row: np.ndarray, class_order: list[str]
) -> tuple[bool, str]:
    """Transparent urgency rule shared by the API and the offline analysis."""
    reasons: list[str] = []
    if pred_class != "control":
        p_pred = float(proba_row[class_order.index(pred_class)])
        if p_pred >= 0.5:
            reasons.append(f"high model confidence {p_pred:.2f} for {CLASS_DISPLAY[pred_class]}")
        for name in URGENT_CLASSES:
            if name == pred_class:
                continue
            p = float(proba_row[class_order.index(name)])
            if p >= 0.30:
                reasons.append(f"{CLASS_DISPLAY[name]} probability {p:.2f}")
    return bool(reasons), "; ".join(reasons)


class ModelService:
    """Thread-safe (read-only) inference wrapper around a fitted bundle."""

    def __init__(self, model_path: str | Path = MODEL_PATH, expected_hash: str | None = None) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artefact not found: {self.model_path}. Run `make train` first."
            )
        self.bundle = joblib.load(self.model_path)
        self.model = self.bundle["model"]
        self.feature_names: list[str] = list(self.bundle.get("feature_names", MODEL_FEATURES))
        self.class_order: list[str] = list(self.bundle.get("class_order", CLASS_ORDER))
        self.thresholds: dict[str, float] = self.bundle.get(
            "thresholds", {c: DEFAULT_THRESHOLD for c in self.class_order}
        )
        self.temperature = float(self.bundle.get("temperature", 1.0) or 1.0)
        self.group_thresholds: dict = self.bundle.get("group_thresholds") or {}
        self.group_spec: str = self.bundle.get("group_spec") or "sex"
        self.conformal: dict = self.bundle.get("conformal") or {}
        self.conformal_by_class: dict = self.bundle.get("conformal_by_class") or {}
        self.calibrators = self.bundle.get("calibrators") or None
        self.abstain_margin: float = float(self.bundle.get("abstain_margin", 0.0) or 0.0)
        self.metadata: dict = self.bundle.get("metadata", {})
        self._explainer = None
        self._verify_integrity(expected_hash)

    # -- integrity ---------------------------------------------------------
    def _verify_integrity(self, expected_hash: str | None) -> None:
        sidecar = self.model_path.with_suffix(".sha256")
        reference = expected_hash
        if reference is None and sidecar.exists():
            reference = sidecar.read_text(encoding="utf-8").strip()
        if reference:
            actual = sha256_file(self.model_path)
            if actual != reference:
                raise ValueError(
                    f"Model artefact hash mismatch: expected {reference}, got {actual}"
                )
            logger.info("Model integrity verified (sha256=%s...)", actual[:16])
        else:
            logger.warning("No model hash available; integrity check skipped")

    # -- inference ---------------------------------------------------------
    def predict_frame(self, X: pd.DataFrame, explain: bool = True) -> list[dict]:
        """Predict a batch of feature rows and return per-row result dicts."""
        X = X.reindex(columns=self.feature_names)
        proba = np.asarray(self.model.predict_proba(X))
        proba = self._temperature_scale(proba)
        if self.calibrators:
            from src.models.calibration import apply_calibrators

            proba = apply_calibrators(proba, self.calibrators)
        if self.group_thresholds:
            if self.group_spec == "sex_age":
                age_labels = {0: "<40", 1: "40-64", 2: "65+"}
                ages = X["age_group"].fillna(-1).tolist()
                group_values = [
                    f"{'Male' if value == 1.0 else 'Female'}|{age_labels.get(int(age), 'unknown')}"
                    for value, age in zip(X["gender_male"].fillna(-1).tolist(), ages)
                ]
            else:
                group_values = [
                    "Male" if value == 1.0 else "Female"
                    for value in X["gender_male"].fillna(-1).tolist()
                ]
            pred_idx = apply_group_thresholds(
                proba, self.thresholds, self.group_thresholds, group_values, self.class_order
            )
        else:
            pred_idx = apply_thresholds(proba, self.thresholds, self.class_order)
        shap_matrix = self._shap_matrix(X) if explain else None
        results = []
        for i in range(len(X)):
            results.append(
                self._row_result(X.iloc[i], proba[i], int(pred_idx[i]), shap_matrix, i)
            )
        return results

    def predict_patient(self, patient: dict[str, Any], explain: bool = True) -> dict:
        """Predict one raw clinical record."""
        return self.predict_frame(raw_patient_to_frame(patient), explain=explain)[0]

    def predict_feature_vector(self, features: dict[str, Any], explain: bool = True) -> dict:
        """Predict one feature-layer event (as produced by the streaming pipeline).

        The event already carries the model features, so it must not be routed
        through :func:`raw_patient_to_frame` (which expects raw ``gender`` and
        ``Positive``/``Negative`` values).  Missing interaction terms are
        reconstructed here.
        """
        frame = add_interaction_features(pd.DataFrame([features]).apply(pd.to_numeric, errors="coerce"))
        return self.predict_frame(frame, explain=explain)[0]

    def prepare_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Add interaction terms and align columns for tabular feature input.

        Processed split files contain ``MODEL_FEATURES`` only; the deployed
        model consumes ``EXTENDED_FEATURES``.  Always use this helper when
        scoring a processed dataframe so the interaction block is not lost.
        """
        return add_interaction_features(frame.copy()).reindex(columns=self.feature_names)

    def _row_result(
        self,
        feature_row: pd.Series,
        proba_row: np.ndarray,
        pred_idx: int,
        shap_matrix: np.ndarray | None,
        row_idx: int,
    ) -> dict:
        # ``pred_idx`` comes from the recall-oriented threshold rule; the
        # displayed primary diagnosis is always the argmax so the UI never shows
        # a class with a lower probability than the top-1.
        argmax_idx = int(np.argmax(proba_row))
        display_class = self.class_order[argmax_idx]
        triage_class = self.class_order[pred_idx]
        ranked = np.argsort(proba_row)[::-1]
        top3 = [
            {
                "class_id": self.class_order[j],
                "disease": CLASS_DISPLAY[self.class_order[j]],
                "probability": round(float(proba_row[j]), 4),
            }
            for j in ranked[:3]
        ]
        urgent, reason = urgency_reason(triage_class, proba_row, self.class_order)
        result = {
            "predicted_class": display_class,
            "predicted_disease": CLASS_DISPLAY[display_class],
            "probability": round(float(proba_row[argmax_idx]), 4),
            "triage_class": triage_class,
            "top3": top3,
            "urgent": urgent,
            "urgent_reason": reason,
            "model_version": str(self.metadata.get("version", "unknown")),
        }
        if self.conformal:
            if self.conformal_by_class:
                prediction_set = [
                    self.class_order[j]
                    for j in range(len(self.class_order))
                    if proba_row[j]
                    >= 1.0
                    - float(
                        self.conformal_by_class.get(
                            self.class_order[j], self.conformal.get("q", 1.0)
                        )
                    )
                ]
            else:
                q = float(self.conformal.get("q", 1.0))
                prediction_set = [
                    self.class_order[j]
                    for j in range(len(self.class_order))
                    if proba_row[j] >= 1.0 - q
                ]
            if not prediction_set:
                prediction_set = [display_class]
            result["prediction_set"] = prediction_set
            result["conformal_alpha"] = self.conformal.get("alpha")
        if self.abstain_margin:
            ordered = np.sort(proba_row)
            margin = float(ordered[-1] - ordered[-2])
            result["abstain"] = bool(margin < self.abstain_margin)
            if result["abstain"]:
                result["requires_review"] = True
                result["review_reason"] = (
                    f"low margin {margin:.3f} < {self.abstain_margin:.3f} between top-1 and top-2"
                )
            else:
                result["requires_review"] = False
        if shap_matrix is not None:
            result["shap_top_features"] = self._top_contributions(
                shap_matrix[row_idx, :, argmax_idx], feature_row
            )
        return result

    def _top_contributions(
        self, shap_row: np.ndarray, feature_row: pd.Series, k: int = 5
    ) -> list[dict]:
        order = np.argsort(np.abs(shap_row))[::-1][:k]
        out = []
        for j in order:
            feature = self.feature_names[j]
            value = feature_row.get(feature)
            out.append(
                {
                    "feature": feature,
                    "value": None if pd.isna(value) else round(float(value), 3),
                    "shap_value": round(float(shap_row[j]), 4),
                    "direction": "increases" if shap_row[j] >= 0 else "decreases",
                }
            )
        return out

    # -- helpers -----------------------------------------------------------
    def _temperature_scale(self, proba: np.ndarray) -> np.ndarray:
        if self.temperature == 1.0:
            return proba
        logits = np.log(np.clip(proba, 1e-12, 1.0)) / self.temperature
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        return exp / exp.sum(axis=1, keepdims=True)

    def _get_explainer(self):
        if self._explainer is None:
            import shap

            self._explainer = shap.TreeExplainer(self.model)
        return self._explainer

    def _shap_matrix(self, X: pd.DataFrame) -> np.ndarray:
        explainer = self._get_explainer()
        values = explainer.shap_values(X)
        if isinstance(values, list):
            arr = np.stack(values, axis=-1)
        else:
            arr = np.asarray(values)
            if arr.ndim == 2:
                arr = arr[..., None]
        if arr.shape[:2] != (len(X), len(self.feature_names)):
            raise ValueError(f"Unexpected SHAP shape: {arr.shape}")
        return arr
