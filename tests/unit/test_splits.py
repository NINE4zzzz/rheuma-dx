"""Tests for split persistence."""
from __future__ import annotations

from src.data.preprocessing import (
    load_split_metadata,
    load_splits,
    save_splits,
    split_dataset,
)


def test_save_and_load_splits(tmp_path, prepared_frame) -> None:
    train, val, test = split_dataset(prepared_frame)
    save_splits(train, val, test, out_dir=tmp_path)
    loaded_train, loaded_val, loaded_test = load_splits(tmp_path)
    assert (len(loaded_train), len(loaded_val), len(loaded_test)) == (len(train), len(val), len(test))
    assert list(loaded_train.columns) == list(train.columns)
    metadata = load_split_metadata(tmp_path)
    assert metadata["sizes"]["train"] == len(train)
    assert metadata["seed"] == 42
