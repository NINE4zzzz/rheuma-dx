"""Tests for the preparation pipeline."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.preprocessing import (
    CLASS_ORDER,
    MODEL_FEATURES,
    add_derived_features,
    clean_dataset,
    get_feature_target,
    normalize_columns,
    prepare_dataset,
    split_dataset,
)


def test_normalize_columns_from_raw(raw_frame: pd.DataFrame) -> None:
    out = normalize_columns(raw_frame)
    assert list(out.columns) == [
        "age", "gender", "esr", "crp", "rf", "anti_ccp", "hla_b27", "ana",
        "anti_ro", "anti_la", "anti_dsdna", "anti_sm", "c3", "c4", "disease",
    ]


def test_normalize_columns_is_idempotent(raw_frame: pd.DataFrame) -> None:
    once = normalize_columns(raw_frame)
    twice = normalize_columns(once)
    pd.testing.assert_frame_equal(once, twice)


def test_normalize_columns_missing_raises(raw_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        normalize_columns(raw_frame.drop(columns=["Age"]))


def test_clean_dataset_encodes_binaries_and_maps_labels(raw_frame: pd.DataFrame) -> None:
    cleaned, qc = clean_dataset(raw_frame)
    assert qc["rows_after"] == len(cleaned)
    assert set(cleaned["disease"].unique()) == set(CLASS_ORDER)
    assert "control" in cleaned["disease"].unique()
    assert cleaned["hla_b27"].dropna().isin([0.0, 1.0]).all()
    assert cleaned["gender_male"].isin([0.0, 1.0]).all()
    assert cleaned["patient_id"].str.match(r"^P\d{6}$").all()
    assert np.issubdtype(cleaned["age"].dtype, np.number)


def test_clean_dataset_removes_duplicates(raw_frame: pd.DataFrame) -> None:
    duplicated = pd.concat([raw_frame, raw_frame.iloc[[0]]], ignore_index=True)
    cleaned, qc = clean_dataset(duplicated)
    assert qc["duplicates_removed"] == 1
    assert len(cleaned) == len(raw_frame)


def test_clean_dataset_rejects_unknown_label(raw_frame: pd.DataFrame) -> None:
    bad = raw_frame.copy()
    bad.loc[0, "Disease"] = "Alien Disease"
    with pytest.raises(ValueError, match="Unknown target labels"):
        clean_dataset(bad)


def test_clean_dataset_handles_invalid_values(raw_frame: pd.DataFrame) -> None:
    bad = raw_frame.copy()
    bad.loc[0, "Gender"] = "Unknown"
    bad.loc[1, "ANA"] = "Maybe"
    bad.loc[2, "ESR"] = -5
    cleaned, qc = clean_dataset(bad)
    assert qc["invalid_gender"] == 1
    assert qc["invalid_ana"] == 1
    assert qc["out_of_range_esr"] == 1
    assert pd.isna(cleaned.loc[0, "gender_male"])
    assert pd.isna(cleaned.loc[1, "ana"])
    assert pd.isna(cleaned.loc[2, "esr"])


def test_add_derived_features(raw_frame: pd.DataFrame) -> None:
    cleaned, _ = clean_dataset(raw_frame)
    out = add_derived_features(cleaned)
    expected_burden = cleaned[
        ["hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"]
    ].sum(axis=1, skipna=True)
    pd.testing.assert_series_equal(
        out["autoantibody_burden"], expected_burden, check_names=False
    )
    assert (out["n_missing"] >= 0).all()
    assert (out["inflammation_index"].dropna() >= 0).all()
    row = out.iloc[0]
    if pd.notna(row["esr"]) and row["esr"] != 0 and pd.notna(row["crp"]):
        assert row["crp_esr_ratio"] == pytest.approx(row["crp"] / row["esr"])


def test_split_dataset_is_stratified_and_disjoint(prepared_frame: pd.DataFrame) -> None:
    train, val, test = split_dataset(prepared_frame, test_size=0.2, val_size=0.2)
    assert len(train) + len(val) + len(test) == len(prepared_frame)
    assert set(train["patient_id"]).isdisjoint(val["patient_id"])
    assert set(train["patient_id"]).isdisjoint(test["patient_id"])
    assert set(val["patient_id"]).isdisjoint(test["patient_id"])
    for split in (train, val, test):
        assert set(split["disease"].unique()) == set(prepared_frame["disease"].unique())


def test_get_feature_target(prepared_frame: pd.DataFrame) -> None:
    X, y = get_feature_target(prepared_frame)
    assert list(X.columns) == MODEL_FEATURES
    assert len(X) == len(y) == len(prepared_frame)


def test_prepare_dataset_accepts_canonical_input(raw_frame: pd.DataFrame) -> None:
    canonical = normalize_columns(raw_frame)
    prepared, qc = prepare_dataset(canonical)
    assert qc["rows_after"] == len(prepared)
    assert "inflammation_index" in prepared.columns
