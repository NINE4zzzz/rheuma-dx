"""Idempotent ETL: raw -> cleaned -> features -> enriched.

Usage::

    python -m src.etl_pipeline --init              # create schemas/tables/functions
    python -m src.etl_pipeline                     # all layers
    python -m src.etl_pipeline --layers cleaned,features

The raw layer must already exist (see ``src.data.load_raw``).  Every layer is
rewritten in a single transaction, so re-running the pipeline converges to the
same state.
"""
from __future__ import annotations

import argparse
import uuid

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.contracts import assert_contract
from src.data.load_raw import get_engine
from src.data.preprocessing import (
    MODEL_FEATURES,
    add_derived_features,
    clean_dataset,
    split_dataset,
)
from src.utils.io import ARTIFACTS_DIR, PROJECT_ROOT, REFERENCE_DIR, save_json
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)
SQL_DIR = PROJECT_ROOT / "sql"
# Dataset freeze date (records were collected 2019-2024).  Using a fixed
# timestamp keeps re-runs idempotent for the point-in-time feature store.
DATA_SNAPSHOT_TS = "2024-12-31T00:00:00Z"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def init_schema(engine: Engine) -> None:
    """Execute schema.sql, layers.sql and feature_store.sql in order."""
    with engine.begin() as conn:
        for name in ("schema.sql", "layers.sql", "feature_store.sql"):
            sql = (SQL_DIR / name).read_text(encoding="utf-8")
            conn.execute(text(sql))
            logger.info("Applied sql/%s", name)


def read_raw(engine: Engine) -> pd.DataFrame:
    """Read the raw layer preserving the original file order."""
    with engine.connect() as conn:
        exists = conn.execute(
            text("SELECT to_regclass('raw.patients') IS NOT NULL")
        ).scalar()
        if not exists:
            raise RuntimeError(
                "raw.patients is empty. Run `python -m src.data.load_raw` first "
                "(or `make data`)."
            )
        df = pd.read_sql(text("SELECT * FROM raw.patients"), conn)
    if "raw_row_id" in df.columns:
        df = df.sort_values("raw_row_id").drop(columns=["raw_row_id"])
    return df.reset_index(drop=True)


def write_layer(df: pd.DataFrame, table: str, engine: Engine, key: str | None = None) -> int:
    """Atomically replace or upsert a table.

    Without ``key`` the table is truncated and reloaded (used for the
    file-derived enriched reference).  With ``key`` a staging table is loaded,
    stale rows are deleted and the rest is upserted, preserving foreign keys.
    """
    schema, name = table.split(".", 1)
    if not key:
        with engine.begin() as conn:
            conn.execute(text(f"TRUNCATE TABLE {schema}.{name}"))
            df.to_sql(name, schema=schema, con=conn, if_exists="append", index=False, chunksize=1000)
        logger.info("Wrote %d rows into %s", len(df), table)
        return len(df)

    if df.empty:
        raise ValueError(f"Refusing to upsert an empty frame into {table}")
    if key not in df.columns:
        raise ValueError(f"Key {key!r} is not a column of {table}")
    staging = f"{name}__staging_{uuid.uuid4().hex[:8]}"
    columns = list(df.columns)
    column_sql = ", ".join(f'"{column}"' for column in columns)
    update_sql = ", ".join(
        f'"{column}" = EXCLUDED."{column}"' for column in columns if column != key
    )
    conflict = f'ON CONFLICT ("{key}") DO UPDATE SET {update_sql}' if update_sql else f'ON CONFLICT ("{key}") DO NOTHING'
    with engine.begin() as conn:
        df.to_sql(staging, schema=schema, con=conn, if_exists="replace", index=False, chunksize=1000)
        conn.execute(
            text(
                f'DELETE FROM "{schema}"."{name}" WHERE "{key}" NOT IN '
                f'(SELECT "{key}" FROM "{schema}"."{staging}")'
            )
        )
        conn.execute(
            text(
                f'INSERT INTO "{schema}"."{name}" ({column_sql}) '
                f'SELECT {column_sql} FROM "{schema}"."{staging}" {conflict}'
            )
        )
        conn.execute(text(f'DROP TABLE "{schema}"."{staging}"'))
    logger.info("Upserted %d rows into %s (key=%s)", len(df), table, key)
    return len(df)


def build_enriched(engine: Engine, source: str = "auto") -> int:
    """Load antibody reference data into ``enriched.antibody_reference``.

    ``auto`` prefers the committed web-scraped file and falls back to the
    curated CSV; ``live`` performs the scraping now; ``fallback`` always uses
    the curated CSV.
    """
    enriched_path = REFERENCE_DIR / "antibody_associations_enriched.csv"
    if source == "live":
        from src.data.scrape_enrichment import enrich

        df = enrich()
    elif source == "auto" and enriched_path.exists():
        df = pd.read_csv(enriched_path, encoding="utf-8")
    else:
        path = REFERENCE_DIR / "antibody_associations.csv"
        df = pd.read_csv(path, encoding="utf-8")
    df = df.rename(columns={"disease": "associated_disease"})
    cols = ["antibody", "associated_disease", "reference_range", "clinical_note", "source"]
    for col in cols:
        if col not in df.columns:
            df[col] = None
    df = df[cols].drop_duplicates(subset=["antibody", "associated_disease"])
    assert_contract(df, "enriched")
    return write_layer(df, "enriched.antibody_reference", engine)


def quality_checks(engine: Engine, prepared: pd.DataFrame) -> dict:
    """Compare DB layer contents with the in-memory prepared frame."""
    report: dict = {"checks": {}, "snapshot_ts": DATA_SNAPSHOT_TS}
    with engine.connect() as conn:
        counts = {
            "raw": conn.execute(text("SELECT count(*) FROM raw.patients")).scalar(),
            "cleaned": conn.execute(text("SELECT count(*) FROM cleaned.patients")).scalar(),
            "features": conn.execute(text("SELECT count(*) FROM features.patient_features")).scalar(),
            "enriched": conn.execute(text("SELECT count(*) FROM enriched.antibody_reference")).scalar(),
            "fs_current": conn.execute(text("SELECT count(*) FROM fs.patient_features")).scalar(),
            "fs_history": conn.execute(text("SELECT count(*) FROM fs.patient_features_history")).scalar(),
        }
        split_counts: dict = dict(
            conn.execute(
                text("SELECT split, count(*) FROM features.patient_features GROUP BY split")
            ).fetchall()
        )
        null_rates: dict = dict(
            conn.execute(
                text(
                    "SELECT 'crp', avg((crp IS NULL)::int) FROM features.patient_features "
                    "UNION ALL SELECT 'anti_dsdna', avg((anti_dsdna IS NULL)::int) FROM features.patient_features "
                    "UNION ALL SELECT 'anti_sm', avg((anti_sm IS NULL)::int) FROM features.patient_features"
                )
            ).fetchall()
        )
    report["row_counts"] = {k: int(v or 0) for k, v in counts.items()}
    report["split_counts"] = {str(k): int(v) for k, v in split_counts.items()}
    report["null_rates"] = {k: round(float(v), 4) for k, v in null_rates.items()}
    report["checks"]["features_row_count_matches"] = counts["features"] == len(prepared)
    report["checks"]["cleaned_row_count_matches"] = counts["cleaned"] == len(prepared)
    report["checks"]["all_splits_present"] = set(split_counts) == {"train", "val", "test"}
    report["checks"]["class_count_is_7"] = prepared["disease"].nunique() == 7
    passed = all(report["checks"].values())
    report["status"] = "PASS" if passed else "FAIL"
    return report


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def run_etl(
    engine: Engine,
    layers: set[str] | None = None,
    init: bool = False,
    enriched_source: str = "auto",
) -> dict:
    """Run the selected layers and return a quality report."""
    set_seed()
    layers = layers or {"cleaned", "features", "enriched"}
    if init:
        init_schema(engine)

    raw = read_raw(engine)
    contract_reports = {"raw": assert_contract(raw, "raw")}
    cleaned, _qc = clean_dataset(raw)
    contract_reports["cleaned"] = assert_contract(cleaned, "cleaned")
    prepared = add_derived_features(cleaned)
    train, val, test = split_dataset(prepared)
    split_map = {
        **{pid: "train" for pid in train["patient_id"]},
        **{pid: "val" for pid in val["patient_id"]},
        **{pid: "test" for pid in test["patient_id"]},
    }
    prepared["split"] = prepared["patient_id"].map(split_map)
    prepared["feature_timestamp"] = pd.Timestamp(DATA_SNAPSHOT_TS)
    contract_reports["features"] = assert_contract(prepared, "features")

    if "cleaned" in layers:
        cleaned_cols = [
            "patient_id", "age", "gender", "gender_male", "esr", "crp", "rf", "anti_ccp",
            "hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm", "c3", "c4",
            "age_group", "disease",
        ]
        write_layer(cleaned[cleaned_cols], "cleaned.patients", engine, key="patient_id")

    if "features" in layers:
        feature_cols = [
            "patient_id", *MODEL_FEATURES, "disease", "split", "feature_timestamp",
        ]
        write_layer(prepared[feature_cols], "features.patient_features", engine, key="patient_id")

    if "enriched" in layers:
        build_enriched(engine, source=enriched_source)

    if "features" in layers:
        with engine.begin() as conn:
            conn.execute(text("SELECT fs.backfill()"))
        logger.info("Feature store backfilled from features.patient_features")

    report = quality_checks(engine, prepared)
    save_json(report, ARTIFACTS_DIR / "etl_quality.json")
    save_json({"contracts": contract_reports}, ARTIFACTS_DIR / "data_contracts.json")
    logger.info("ETL quality status: %s", report["status"])
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rheuma-dx ETL pipeline")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--layers", default="cleaned,features,enriched")
    parser.add_argument("--init", action="store_true", help="create schemas/tables/functions first")
    parser.add_argument("--enriched-source", choices=["auto", "fallback", "live"], default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = get_engine(args.database_url)
    run_etl(
        engine,
        layers={part.strip() for part in args.layers.split(",") if part.strip()},
        init=args.init,
        enriched_source=args.enriched_source,
    )


if __name__ == "__main__":
    main()
