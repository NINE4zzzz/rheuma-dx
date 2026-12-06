"""Tests for IO helpers."""
from __future__ import annotations

import numpy as np

from src.utils import io as io_module
from src.utils.io import load_csv, load_json, save_csv, save_json


def test_json_roundtrip_with_numpy_types(tmp_path) -> None:
    path = tmp_path / "nested" / "doc.json"
    payload = {"int": np.int64(3), "arr": np.array([1.0, 2.0]), "label": "Сыворотка"}
    save_json(payload, path)
    loaded = load_json(path)
    assert loaded == {"int": 3, "arr": [1.0, 2.0], "label": "Сыворотка"}


def test_json_default_rejects_unknown(tmp_path) -> None:
    import pytest

    with pytest.raises(TypeError):
        save_json({"bad": object()}, tmp_path / "bad.json")


def test_csv_roundtrip(tmp_path, prepared_frame) -> None:
    path = tmp_path / "frame.csv"
    save_csv(prepared_frame.head(10), path)
    loaded = load_csv(path)
    assert len(loaded) == 10
    assert list(loaded.columns) == list(prepared_frame.columns)


def test_ensure_dirs_creates_outputs(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(io_module, "PROCESSED_DIR", tmp_path / "processed")
    monkeypatch.setattr(io_module, "ARTIFACTS_DIR", tmp_path / "artifacts")
    monkeypatch.setattr(io_module, "SHAP_DIR", tmp_path / "artifacts" / "shap")
    monkeypatch.setattr(io_module, "FIGURES_DIR", tmp_path / "artifacts" / "figures")
    monkeypatch.setattr(io_module, "COVERAGE_DIR", tmp_path / "artifacts" / "coverage")
    io_module.ensure_dirs()
    assert (tmp_path / "processed").exists()
    assert (tmp_path / "artifacts" / "shap").exists()
