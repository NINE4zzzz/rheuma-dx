"""Tests for the out-of-distribution guard."""
from __future__ import annotations

import pandas as pd

from src.models.ood import build_reference_ranges, check_patient


def _reference() -> dict:
    frame = pd.DataFrame(
        {
            "age": [30, 40, 50, 60],
            "esr": [5, 10, 20, 30],
            "crp": [1.0, 2.0, 5.0, 10.0],
            "rf": [0.0, 5.0, 10.0, 20.0],
            "anti_ccp": [0.0, 1.0, 2.0, 3.0],
            "c3": [80, 90, 100, 110],
            "c4": [10, 15, 20, 25],
        }
    )
    return build_reference_ranges(frame, source="unit-test")


def _patient(**kwargs) -> dict:
    base = {
        "age": 40,
        "gender": "Female",
        "esr": 10.0,
        "crp": 2.0,
        "rf": 5.0,
        "anti_ccp": 1.0,
        "hla_b27": "Negative",
        "ana": "Negative",
        "anti_ro": "Negative",
        "anti_la": "Negative",
        "anti_dsdna": "Negative",
        "anti_sm": "Negative",
        "c3": 90.0,
        "c4": 15.0,
    }
    base.update(kwargs)
    return base


def test_reference_contains_all_numeric_fields() -> None:
    reference = _reference()
    assert set(reference["numeric"]) == {"age", "esr", "crp", "rf", "anti_ccp", "c3", "c4"}
    assert reference["binary_allowed"] == ["Positive", "Negative"]


def test_normal_patient_has_no_issues() -> None:
    result = check_patient(_patient(), _reference())
    assert result["out_of_distribution"] is False
    assert result["outside_reference_range"] is False
    assert result["ood_features"] == []


def test_value_above_training_max_is_severe() -> None:
    result = check_patient(_patient(crp=400.0), _reference())
    assert result["out_of_distribution"] is True
    assert "crp" in [issue["feature"] for issue in result["ood_features"]]
    assert result["ood_warning"]


def test_value_between_p99_and_max_is_warning() -> None:
    reference = _reference()
    stats = reference["numeric"]["crp"]
    value = (stats["p99"] + stats["max"]) / 2
    result = check_patient(_patient(crp=value), reference)
    assert result["out_of_distribution"] is False
    assert result["outside_reference_range"] is True
    assert result["ood_features"][0]["severity"] == "warning"


def test_invalid_binary_value_is_severe() -> None:
    result = check_patient(_patient(hla_b27="Maybe"), _reference())
    assert result["out_of_distribution"] is True
    assert result["ood_features"][0]["feature"] == "hla_b27"


def test_missing_values_are_not_ood() -> None:
    result = check_patient(_patient(crp=None, ana=None), _reference())
    assert result["outside_reference_range"] is False
