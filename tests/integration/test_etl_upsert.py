"""ETL upsert behaviour against the real Postgres."""
from __future__ import annotations

import os

import pandas as pd
import pytest
from sqlalchemy import text

from src.data.load_raw import get_engine
from src.etl_pipeline import write_layer

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with Postgres running",
)


def test_write_layer_upsert_updates_inserts_and_deletes() -> None:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS public.upsert_demo"))
        conn.execute(text("CREATE TABLE public.upsert_demo (id int PRIMARY KEY, value text, extra int)"))
    try:
        write_layer(
            pd.DataFrame({"id": [1, 2], "value": ["a", "b"], "extra": [10, 20]}),
            "public.upsert_demo",
            engine,
            key="id",
        )
        write_layer(
            pd.DataFrame({"id": [2, 3], "value": ["B", "c"], "extra": [21, 30]}),
            "public.upsert_demo",
            engine,
            key="id",
        )
        with engine.connect() as conn:
            rows = conn.execute(
                text("SELECT id, value, extra FROM public.upsert_demo ORDER BY id")
            ).fetchall()
        assert rows == [(2, "B", 21), (3, "c", 30)]
    finally:
        with engine.begin() as conn:
            conn.execute(text("DROP TABLE IF EXISTS public.upsert_demo"))


def test_write_layer_rejects_empty_upsert() -> None:
    with pytest.raises(ValueError, match="empty frame"):
        write_layer(pd.DataFrame(columns=["id"]), "public.upsert_demo", object(), key="id")
