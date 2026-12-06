-- Logical schemas for the rheuma-dx data platform.
-- Raw -> Cleaned -> Features -> Enriched, plus the feature store and
-- prediction/streaming tables.

CREATE SCHEMA IF NOT EXISTS raw;
CREATE SCHEMA IF NOT EXISTS cleaned;
CREATE SCHEMA IF NOT EXISTS features;
CREATE SCHEMA IF NOT EXISTS enriched;
CREATE SCHEMA IF NOT EXISTS fs;
CREATE SCHEMA IF NOT EXISTS predictions;

COMMENT ON SCHEMA raw IS 'Immutable source data exactly as delivered by the lab/LIS (one table per source file)';
COMMENT ON SCHEMA cleaned IS 'Typed, de-duplicated and validated data (binary lab results encoded 0/1)';
COMMENT ON SCHEMA features IS 'ML-ready feature table with the deterministic train/val/test split';
COMMENT ON SCHEMA enriched IS 'Reference data joined from public sources (antibody-disease associations, ranges)';
COMMENT ON SCHEMA fs IS 'Feature store: offline (Postgres) current + point-in-time history';
COMMENT ON SCHEMA predictions IS 'Streaming inference results, idempotent by event_id';
