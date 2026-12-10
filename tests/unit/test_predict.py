"""Tests for model loading, integrity checks and inference."""
from __future__ import annotations

import joblib
import numpy as np
import pytest

from src.data.preprocessing import MODEL_FEATURES
from src.models.predict import ModelService, raw_patient_to_frame, sha256_file, urgency_reason


def test_predict_patient_returns_ranked_diagnosis(toy_model_service: ModelService, toy_patient) -> None:
    result = toy_model_service.predict_patient(toy_patient)
    assert len(result["top3"]) == 3
    probs = [item["probability"] for item in result["top3"]]
    assert probs == sorted(probs, reverse=True)
    assert result["predicted_class"] == result["top3"][0]["class_id"]
    assert result["shap_top_features"]
    assert result["model_version"] == "test-0.1"
    top_ids = [item["class_id"] for item in result["top3"]]
    assert len(set(top_ids)) == 3
    assert result["predicted_class"] in {
        "rheumatoid_arthritis", "ankylosing_spondylitis", "sjogren_syndrome",
        "psoriatic_arthritis", "systemic_lupus_erythematosus", "reactive_arthritis", "control",
    }


def test_shap_contributions_are_ranked(toy_model_service: ModelService, toy_patient) -> None:
    result = toy_model_service.predict_patient(toy_patient)
    values = [abs(c["shap_value"]) for c in result["shap_top_features"]]
    assert values == sorted(values, reverse=True)
    assert all(c["direction"] in {"increases", "decreases"} for c in result["shap_top_features"])


def test_hash_mismatch_is_detected(toy_model_service: ModelService, tmp_path) -> None:
    path = toy_model_service.model_path
    path.write_bytes(path.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        ModelService(path)


def test_missing_artefact_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        ModelService(tmp_path / "does_not_exist.joblib")


def test_raw_patient_to_frame_missing_optional_labs(toy_patient) -> None:
    from src.data.preprocessing import MODEL_FEATURES

    frame = raw_patient_to_frame({"age": 30, "gender": "Male"})
    assert set(MODEL_FEATURES).issubset(frame.columns)
    assert frame["esr"].isna().all()
    assert frame["gender_male"].iloc[0] == 1.0
    assert frame["n_missing"].iloc[0] > 0


def test_predict_feature_vector_accepts_nulls(toy_model_service: ModelService) -> None:
    features = {name: None for name in MODEL_FEATURES}
    features.update({"age": 45.0, "gender_male": 0.0, "age_group": 1.0, "hla_b27": 1.0})
    result = toy_model_service.predict_feature_vector(features, explain=False)
    assert result["predicted_class"]
    assert len(result["top3"]) == 3


def test_mondrian_conformal_and_abstain_fields(toy_model_service: ModelService, toy_patient, tmp_path) -> None:
    bundle = joblib.load(toy_model_service.model_path)
    bundle["conformal"] = {"alpha": 0.1, "q": 0.5}
    bundle["conformal_by_class"] = {name: 0.5 for name in bundle["class_order"]}
    bundle["abstain_margin"] = 0.99
    path = tmp_path / "bundle_v12.joblib"
    joblib.dump(bundle, path)
    path.with_suffix(".sha256").write_text(sha256_file(path), encoding="utf-8")

    result = ModelService(path).predict_patient(toy_patient, explain=False)
    assert result["prediction_set"]
    assert set(result["prediction_set"]) <= set(bundle["class_order"])
    assert result["abstain"] is True
    assert result["requires_review"] is True
    assert "low margin" in result["review_reason"]


def test_temperature_scaling_normalises(toy_model_service: ModelService) -> None:
    toy_model_service.temperature = 2.0
    proba = np.array([[0.7, 0.2, 0.1, 0.0, 0.0, 0.0, 0.0]])
    out = toy_model_service._temperature_scale(proba)
    assert out.shape == proba.shape
    assert np.isclose(out.sum(), 1.0)
    assert out.max() < proba.max()


def test_urgency_rule_flags_high_confidence_disease() -> None:
    proba = np.zeros(7)
    proba[0] = 0.8
    urgent, reason = urgency_reason("rheumatoid_arthritis", proba, [
        "rheumatoid_arthritis",
        "ankylosing_spondylitis",
        "sjogren_syndrome",
        "psoriatic_arthritis",
        "systemic_lupus_erythematosus",
        "reactive_arthritis",
        "control",
    ])
    assert urgent is True
    assert "high model confidence" in reason


def test_urgency_rule_ignores_control() -> None:
    proba = np.zeros(7)
    proba[6] = 0.9
    urgent, _ = urgency_reason("control", proba, [
        "rheumatoid_arthritis",
        "ankylosing_spondylitis",
        "sjogren_syndrome",
        "psoriatic_arthritis",
        "systemic_lupus_erythematosus",
        "reactive_arthritis",
        "control",
    ])
    assert urgent is False
