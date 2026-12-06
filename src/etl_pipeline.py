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
from pathlib import Path

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.data.load_raw import get_engine
from src.data.preprocessing import (
    CLASS_ORDER,
    MODEL_FEATURES,
    clean_dataset,
    add_derived_features,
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


def write_layer(df: pd.DataFrame, table: str, engine: Engine) -> int:
    """Atomically replace the content of ``table`` with ``df``."""
    schema, name = table.split(".", 1)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE TABLE {schema}.{name}"))
        df.to_sql(name, schema=schema, con=conn, if_exists="append", index=False, chunksize=1000)
    logger.info("Wrote %d rows into %s", len(df), table)
    return len(df)


def build_enriched(engine: Engine, source: str = "fallback") -> int:
    """Load antibody reference data into ``enriched.antibody_reference``."""
    if source == "live":
        from src.data.scrape_enrichment import enrich

        df = enrich()
    else:
        path = REFERENCE_DIR / "antibody_associations.csv"
        df = pd.read_csv(path, encoding="utf-8")
    df = df.rename(columns={"disease": "associated_disease"})
    cols = ["antibody", "associated_disease", "reference_range", "clinical_note", "source"]
    for col in cols:
        if col not in df.columns:
            df[col] = None
    df = df[cols].drop_duplicates(subset=["antibody", "associated_disease"])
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
        split_counts = dict(
            conn.execute(
                text("SELECT split, count(*) FROM features.patient_features GROUP BY split")
            ).fetchall()
        )
        null_rates = dict(
            conn.execute(
                text(
                    "SELECT 'crp', avg((crp IS NULL)::int) FROM features.patient_features "
                    "UNION ALL SELECT 'anti_dsdna', avg((anti_dsdna IS NULL)::int) FROM features.patient_features "
                    "UNION ALL SELECT 'anti_sm', avg((anti_sm IS NULL)::int) FROM features.patient_features"
                )
            ).fetchall()
        )
    report["row_counts"] = {k: int(v) for k, v in counts.items()}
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
    enriched_source: str = "fallback",
) -> dict:
    """Run the selected layers and return a quality report."""
    set_seed()
    layers = layers or {"cleaned", "features", "enriched"}
    if init:
        init_schema(engine)

    raw = read_raw(engine)
    cleaned, _qc = clean_dataset(raw)
    prepared = add_derived_features(cleaned)
    train, val, test = split_dataset(prepared)
    split_map = {
        **{pid: "train" for pid in train["patient_id"]},
        **{pid: "val" for pid in val["patient_id"]},
        **{pid: "test" for pid in test["patient_id"]},
    }
    prepared["split"] = prepared["patient_id"].map(split_map)
    prepared["feature_timestamp"] = pd.Timestamp(DATA_SNAPSHOT_TS)

    if "cleaned" in layers:
        cleaned_cols = [
            "patient_id", "age", "gender", "gender_male", "esr", "crp", "rf", "anti_ccp",
            "hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm", "c3", "c4",
            "age_group", "disease",
        ]
        write_layer(cleaned[cleaned_cols], "cleaned.patients", engine)

    if "features" in layers:
        feature_cols = [
            "patient_id", *MODEL_FEATURES, "disease", "split", "feature_timestamp",
        ]
        write_layer(prepared[feature_cols], "features.patient_features", engine)

    if "enriched" in layers:
        build_enriched(engine, source=enriched_source)

    if "features" in layers:
        with engine.begin() as conn:
            conn.execute(text("SELECT fs.backfill()"))
        logger.info("Feature store backfilled from features.patient_features")

    report = quality_checks(engine, prepared)
    save_json(report, ARTIFACTS_DIR / "etl_quality.json")
    logger.info("ETL quality status: %s", report["status"])
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="rheuma-dx ETL pipeline")
    parser.add_argument("--database-url", default=None)
    parser.add_argument("--layers", default="cleaned,features,enriched")
    parser.add_argument("--init", action="store_true", help="create schemas/tables/functions first")
    parser.add_argument("--enriched-source", choices=["fallback", "live"], default="fallback")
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
