"""Load the raw Excel workbook into the PostgreSQL ``raw`` layer.

Usage::

    python -m src.data.load_raw

The script reads ``RAW_DATA_PATH`` (default: data/raw/...xlsx), performs the
column normalisation, and writes the untouched published columns into
``raw.patients``.  A local CSV snapshot is always written so that downstream
steps can run without a database.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.data.preprocessing import load_raw_excel, normalize_columns
from src.utils.io import PROCESSED_DIR, RAW_EXCEL
from src.utils.logging import get_logger

logger = get_logger(__name__)
RAW_TABLE = "raw.patients"
SNAPSHOT = PROCESSED_DIR / "raw_snapshot.csv"


def get_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy engine from ``DATABASE_URL``."""
    load_dotenv()
    url = database_url or os.getenv(
        "DATABASE_URL", "postgresql+psycopg2://rheuma:rheuma@localhost:5433/rheuma"
    )
    return create_engine(url, pool_pre_ping=True)


def load_raw(df: pd.DataFrame, engine: Engine, table: str = RAW_TABLE) -> int:
    """(Re)create ``raw.patients`` preserving the original file order."""
    df = df.copy()
    if "raw_row_id" not in df.columns:
        df.insert(0, "raw_row_id", range(1, len(df) + 1))
    with engine.begin() as conn:
        conn.execute(text("CREATE SCHEMA IF NOT EXISTS raw"))
    df.to_sql(
        name=table.split(".", 1)[1],
        schema=table.split(".", 1)[0],
        con=engine,
        if_exists="replace",
        index=False,
        chunksize=1000,
    )
    logger.info("Wrote %d rows into %s", len(df), table)
    return len(df)


def main() -> None:
    """CLI entry point."""
    raw = load_raw_excel(RAW_EXCEL)
    normalised = normalize_columns(raw)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    snapshot = normalised.copy()
    snapshot.insert(0, "raw_row_id", range(1, len(snapshot) + 1))
    snapshot.to_csv(SNAPSHOT, index=False, encoding="utf-8")
    logger.info("Saved local snapshot to %s", SNAPSHOT)
    engine = get_engine()
    load_raw(normalised, engine)


if __name__ == "__main__":
    main()
