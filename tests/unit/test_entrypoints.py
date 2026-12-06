"""Tests for script entry points and dependency wiring (no external services)."""
from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from fastapi import HTTPException


def test_make_dataset_main(tmp_path, monkeypatch, raw_frame) -> None:
    from src.data import make_dataset
    from src.data.preprocessing import prepare_dataset

    prepared, _ = prepare_dataset(raw_frame)
    monkeypatch.setattr(make_dataset, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(make_dataset, "prepare_dataset", lambda: (prepared, {"rows": len(prepared)}))
    monkeypatch.setattr(
        make_dataset,
        "split_dataset",
        lambda df: (df.iloc[:40], df.iloc[40:55], df.iloc[55:]),
    )
    make_dataset.main()
    assert (tmp_path / "prepared.csv").exists()
    assert (tmp_path / "train.csv").exists()
    assert (tmp_path / "split_metadata.json").exists()


def test_train_baseline_main(tmp_path, monkeypatch, prepared_frame) -> None:
    from src.data.preprocessing import split_dataset
    from src.models import train_baseline as tb

    splits = split_dataset(prepared_frame)
    captured: dict = {}
    monkeypatch.setattr(tb, "load_splits", lambda: splits)
    monkeypatch.setattr(tb, "FIGURES_DIR", tmp_path)
    monkeypatch.setattr(tb, "ARTIFACTS_DIR", tmp_path)
    monkeypatch.setattr(tb, "update_metrics", lambda key, payload: captured.update({key: payload}))
    tb.main()
    assert "baseline_logreg" in captured
    assert captured["baseline_logreg"]["test"]["macro_f1"] > 0
    assert (tmp_path / "baseline_logreg.joblib").exists()


def test_materialize_main(monkeypatch) -> None:
    from src.features import materialize

    calls: dict = {}

    class FakeStore:
        def __init__(self, *args, **kwargs):
            pass

        def materialize(self, ids, ttl):
            calls["ids"] = ids
            calls["ttl"] = ttl
            return 0

    class FakeRedis:
        @classmethod
        def from_url(cls, *args, **kwargs):
            return object()

    monkeypatch.setattr(materialize, "FeatureStore", FakeStore)
    monkeypatch.setattr(materialize, "get_engine", lambda: object())
    monkeypatch.setattr(materialize.redis, "Redis", FakeRedis)
    monkeypatch.setattr("sys.argv", ["materialize"])
    materialize.main()
    assert calls["ttl"] == 3600


def test_require_model_raises_503(monkeypatch) -> None:
    from src.api import deps

    def broken():
        raise FileNotFoundError("no model")

    monkeypatch.setattr(deps, "get_model_service", broken)
    with pytest.raises(HTTPException) as exc:
        deps.require_model()
    assert exc.value.status_code == 503


def test_get_feature_store_returns_none_when_redis_down(monkeypatch) -> None:
    from src.api import deps

    deps.get_feature_store.cache_clear()

    class BrokenRedis:
        @classmethod
        def from_url(cls, *args, **kwargs):
            raise ConnectionError("redis down")

    monkeypatch.setattr(deps.redis, "Redis", BrokenRedis)
    assert deps.get_feature_store() is None
    with pytest.raises(HTTPException):
        deps.require_feature_store()
    deps.get_feature_store.cache_clear()


def test_get_engine_accepts_explicit_url() -> None:
    from src.data.load_raw import get_engine

    engine = get_engine("sqlite:///:memory:")
    assert str(engine.url).startswith("sqlite")


def test_load_raw_adds_row_id(monkeypatch, raw_frame) -> None:
    import pandas as pd

    from src.data import load_raw
    from src.data.preprocessing import normalize_columns

    captured: dict = {}

    def fake_to_sql(self, name, schema, con, if_exists, index, chunksize):
        captured.update({"name": name, "schema": schema, "rows": len(self)})
        captured["columns"] = list(self.columns)

    monkeypatch.setattr(pd.DataFrame, "to_sql", fake_to_sql)
    engine = MagicMock()
    n = load_raw.load_raw(normalize_columns(raw_frame), engine)
    assert n == len(raw_frame)
    assert captured["schema"] == "raw" and captured["name"] == "patients"
    assert captured["columns"][0] == "raw_row_id"
