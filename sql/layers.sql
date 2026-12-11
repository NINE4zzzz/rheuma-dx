-- Table definitions for the raw / cleaned / features / enriched / predictions layers.
-- raw.patients mirrors the published workbook; load_raw.py replaces it with the
-- actual file contents, while this DDL keeps a fresh database usable in CI.

CREATE TABLE IF NOT EXISTS raw.patients (
    raw_row_id bigint,
    age        bigint,
    gender     text,
    esr        double precision,
    crp        double precision,
    rf         double precision,
    anti_ccp   double precision,
    hla_b27    text,
    ana        text,
    anti_ro    text,
    anti_la    text,
    anti_dsdna text,
    anti_sm    text,
    c3         double precision,
    c4         double precision,
    disease    text
);

-- ---------------------------------------------------------------------------
-- CLEANED
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS cleaned.patients (
    patient_id        text PRIMARY KEY,
    age               integer,
    gender            text CHECK (gender IN ('Male', 'Female')),
    gender_male       double precision,
    esr               double precision,
    crp               double precision,
    rf                double precision,
    anti_ccp          double precision,
    hla_b27           double precision CHECK (hla_b27 IN (0, 1) OR hla_b27 IS NULL),
    ana               double precision CHECK (ana IN (0, 1) OR ana IS NULL),
    anti_ro           double precision CHECK (anti_ro IN (0, 1) OR anti_ro IS NULL),
    anti_la           double precision CHECK (anti_la IN (0, 1) OR anti_la IS NULL),
    anti_dsdna        double precision CHECK (anti_dsdna IN (0, 1) OR anti_dsdna IS NULL),
    anti_sm           double precision CHECK (anti_sm IN (0, 1) OR anti_sm IS NULL),
    c3                double precision,
    c4                double precision,
    age_group         integer CHECK (age_group BETWEEN 0 AND 2),
    disease           text NOT NULL,
    cleaned_at        timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_cleaned_disease ON cleaned.patients (disease);

-- ---------------------------------------------------------------------------
-- FEATURES (ML-ready)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS features.patient_features (
    patient_id           text PRIMARY KEY,
    age                  double precision,
    gender_male          double precision,
    esr                  double precision,
    crp                  double precision,
    rf                   double precision,
    anti_ccp             double precision,
    hla_b27              double precision,
    ana                  double precision,
    anti_ro              double precision,
    anti_la              double precision,
    anti_dsdna           double precision,
    anti_sm              double precision,
    c3                   double precision,
    c4                   double precision,
    age_group            double precision,
    crp_esr_ratio        double precision,
    inflammation_index   double precision,
    rf_ccp_ratio         double precision,
    complement_ratio     double precision,
    autoantibody_burden  double precision,
    n_missing            integer,
    disease              text NOT NULL,
    split                text CHECK (split IN ('train', 'val', 'test')),
    feature_timestamp    timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_features_disease ON features.patient_features (disease);
CREATE INDEX IF NOT EXISTS ix_features_split ON features.patient_features (split);

-- ---------------------------------------------------------------------------
-- ENRICHED (external reference data)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS enriched.antibody_reference (
    antibody            text NOT NULL,
    associated_disease  text NOT NULL,
    reference_range     text,
    clinical_note       text,
    source              text NOT NULL,
    fetched_at          timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (antibody, associated_disease)
);

-- ---------------------------------------------------------------------------
-- PREDICTIONS (written by the streaming consumer)
-- ---------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS predictions.patient_predictions (
    event_id        text PRIMARY KEY,
    patient_id      text NOT NULL,
    predicted_class text NOT NULL,
    true_class      text,
    probabilities   jsonb NOT NULL,
    top3            jsonb NOT NULL,
    urgent          boolean NOT NULL DEFAULT false,
    model_version   text NOT NULL,
    latency_ms      double precision,
    created_at      timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_predictions_patient ON predictions.patient_predictions (patient_id);
CREATE INDEX IF NOT EXISTS ix_predictions_created ON predictions.patient_predictions (created_at);
