-- Shadow A/B: paired champion/challenger predictions on the same encounters.
CREATE SCHEMA IF NOT EXISTS shadow;

CREATE TABLE IF NOT EXISTS shadow.prediction_pairs (
    event_id             TEXT PRIMARY KEY,
    patient_id           TEXT NOT NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now(),
    champion_class       TEXT NOT NULL,
    challenger_class     TEXT NOT NULL,
    champion_top3        JSONB NOT NULL,
    challenger_top3      JSONB NOT NULL,
    champion_probability DOUBLE PRECISION,
    challenger_probability DOUBLE PRECISION,
    champion_urgent      BOOLEAN NOT NULL DEFAULT FALSE,
    challenger_urgent    BOOLEAN NOT NULL DEFAULT FALSE,
    true_class           TEXT,
    outcome_recorded_at  TIMESTAMPTZ,
    metadata             JSONB NOT NULL DEFAULT '{}'::jsonb
);

CREATE INDEX IF NOT EXISTS idx_shadow_pairs_created_at
    ON shadow.prediction_pairs (created_at);
CREATE INDEX IF NOT EXISTS idx_shadow_pairs_true_class
    ON shadow.prediction_pairs (true_class);
