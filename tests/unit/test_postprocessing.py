"""Tests for the post-processing application helpers."""
from __future__ import annotations

from src.models import postprocessing
from src.models.predict import ModelService


def test_recall_summary_perfect_predictions() -> None:
    import numpy as np

    y = np.array([0, 1, 2, 3, 4, 5, 6])
    result = postprocessing._recall_summary(y, y)
    assert result["macro_recall"] == 1.0
    assert result["min_class_recall"] == 1.0
    assert len(result["per_class"]) == 7


def test_apply_postprocessing_writes_versioned_bundle(toy_model_service: ModelService, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(postprocessing, "ARTIFACTS_DIR", tmp_path)
    result = {
        "conformal": {
            "alpha": 0.1,
            "mondrian": {
                "q_by_class": {name: 0.5 for name in toy_model_service.class_order},
                "avg_set_size": 1.2,
                "empirical_coverage": 0.91,
            },
            "global": {"empirical_coverage": 0.89},
            "min_class_coverage_mondrian": 0.88,
        },
        "abstain": {"threshold": 0.2, "deferral_rate": 0.05},
        "decision": {"calibration": {"adopted": False}},
    }

    applied = postprocessing.apply_postprocessing(toy_model_service, result, version="9.9.9")

    assert applied["version"] == "9.9.9"
    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "model.sha256").exists()
    reloaded = ModelService(tmp_path / "model.joblib")
    assert reloaded.metadata["version"] == "9.9.9"
    assert reloaded.abstain_margin == 0.2
    assert set(reloaded.conformal_by_class) == set(toy_model_service.class_order)
