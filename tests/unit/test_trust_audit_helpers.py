"""Tests for trust-audit helper functions."""
from __future__ import annotations

import pandas as pd

from src.models.trust_audit import feature_sets, near_duplicate_report


def test_feature_sets_remove_the_expected_blocks() -> None:
    full = ["age", "gender_male", "crp", "esr", "rf", "anti_ccp", "hla_b27", "ana", "crp_esr_ratio"]
    sets = feature_sets(full)
    assert sets["full"] == full
    assert "hla_b27" not in sets["no_ena_antibodies"]
    assert "ana" not in sets["no_ena_antibodies"]
    assert "rf" not in sets["no_immunology"]
    assert "anti_ccp" not in sets["no_immunology"]
    assert set(sets["inflammation_only"]) == {"age", "gender_male", "crp", "esr", "crp_esr_ratio"}


def test_near_duplicate_report_detects_cross_split_overlap() -> None:
    columns = ["age", "gender", "esr", "crp", "rf", "anti_ccp", "hla_b27", "ana",
               "anti_ro", "anti_la", "anti_dsdna", "anti_sm", "c3", "c4"]
    train = pd.DataFrame([[45, "Male", 10, 2, 5, 1, 0, 1, 0, 0, 0, 0, 100, 20]], columns=columns)
    test = pd.concat([train, train], ignore_index=True)
    val = train.copy()
    report = near_duplicate_report(train, val, test)
    assert report["test_rows_with_train_duplicate"] == 1
    assert report["test_duplicate_rate"] > 0
    assert report["val_rows_with_train_duplicate"] == 1
