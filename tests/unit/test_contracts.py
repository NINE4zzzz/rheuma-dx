"""Tests for the ETL data contracts."""
from __future__ import annotations

import pandas as pd
import pytest

from src.data.contracts import assert_contract, validate_contract
from src.data.preprocessing import CLASS_ORDER, MODEL_FEATURES


def _cleaned() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "patient_id": "P000001",
                "age": 45,
                "gender": "Female",
                "esr": 20.0,
                "crp": 5.0,
                "rf": 10.0,
                "anti_ccp": 2.0,
                "hla_b27": 0.0,
                "ana": 1.0,
                "anti_ro": 0.0,
                "anti_la": 0.0,
                "anti_dsdna": 0.0,
                "anti_sm": 0.0,
                "c3": 120.0,
                "c4": 30.0,
                "disease": CLASS_ORDER[0],
            }
        ]
    )


def _features() -> pd.DataFrame:
    row = {"patient_id": "P000001", "disease": CLASS_ORDER[0], "split": "train"}
    for name in MODEL_FEATURES:
        row[name] = 0.5
    row.update({"age": 45.0, "gender_male": 0.0, "hla_b27": 1.0, "age_group": 1.0})
    return pd.DataFrame([row])


def test_cleaned_contract_passes() -> None:
    report = assert_contract(_cleaned(), "cleaned")
    assert report["status"] == "PASS"


def test_duplicate_patient_id_fails() -> None:
    frame = pd.concat([_cleaned(), _cleaned()], ignore_index=True)
    report = validate_contract(frame, "cleaned")
    assert report["status"] == "FAIL"
    assert "unique:patient_id" in report["failed"]


def test_out_of_range_value_fails() -> None:
    frame = _cleaned()
    frame.loc[0, "crp"] = 500.0
    report = validate_contract(frame, "cleaned")
    assert report["status"] == "FAIL"
    assert "max:crp" in report["failed"]


def test_features_contract_passes() -> None:
    report = assert_contract(_features(), "features")
    assert report["status"] == "PASS"


def test_enriched_contract_requires_antibody() -> None:
    good = pd.DataFrame(
        [{"antibody": "ANA", "associated_disease": "SLE", "source": "Wikipedia"}]
    )
    assert validate_contract(good, "enriched")["status"] == "PASS"
    bad = good.rename(columns={"antibody": "something_else"})
    assert validate_contract(bad, "enriched")["status"] == "FAIL"


def _raw() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "age": 45,
                "gender": "Female",
                "disease": CLASS_ORDER[0],
                "esr": 20.0,
                "crp": 5.0,
                "rf": 10.0,
                "anti_ccp": 2.0,
                "hla_b27": "Negative",
                "ana": "Positive",
                "anti_ro": "Negative",
                "anti_la": "Negative",
                "anti_dsdna": "Negative",
                "anti_sm": "Negative",
                "c3": 120.0,
                "c4": 30.0,
            }
        ]
    )


def test_raw_contract_accepts_text_binary_values() -> None:
    report = validate_contract(_raw(), "raw")
    assert report["status"] == "PASS"


def test_invalid_categorical_value_fails() -> None:
    frame = _raw()
    frame.loc[0, "gender"] = "Unknown"
    report = validate_contract(frame, "raw")
    assert report["status"] == "FAIL"
    assert "allowed:gender" in report["failed"]


def test_required_value_null_fails() -> None:
    frame = _raw()
    frame.loc[0, "age"] = None
    report = validate_contract(frame, "raw")
    assert report["status"] == "FAIL"
    assert "null_rate:age" in report["failed"]


def test_non_numeric_value_fails() -> None:
    frame = _raw()
    frame["esr"] = frame["esr"].astype(object)
    frame.loc[0, "esr"] = "not a number"
    report = validate_contract(frame, "raw")
    assert report["status"] == "FAIL"
    assert "numeric:esr" in report["failed"]


def test_assert_contract_raises_on_failure() -> None:
    frame = _cleaned()
    frame.loc[0, "crp"] = 500.0
    with pytest.raises(ValueError, match="cleaned"):
        assert_contract(frame, "cleaned")
