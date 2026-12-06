-- Feature store (offline Postgres + online Redis).
-- The wide current table serves low-latency lookups; the history table enables
-- point-in-time (as-of) retrieval for leakage-free training sets.

CREATE TABLE IF NOT EXISTS fs.patient_features (
    entity_id          text PRIMARY KEY,
    age                double precision,
    gender_male        double precision,
    rf                 double precision,
    anti_ccp           double precision,
    ana                double precision,
    anti_dsdna         double precision,
    c3                 double precision,
    c4                 double precision,
    payload            jsonb NOT NULL DEFAULT '{}'::jsonb,
    feature_timestamp  timestamptz NOT NULL,
    updated_at         timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS fs.patient_features_history (
    history_id         bigserial PRIMARY KEY,
    entity_id          text NOT NULL,
    payload            jsonb NOT NULL,
    feature_timestamp  timestamptz NOT NULL,
    event_id           text UNIQUE,
    created_at         timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS ix_fs_history_entity_ts
    ON fs.patient_features_history (entity_id, feature_timestamp DESC);

CREATE TABLE IF NOT EXISTS fs.materialization_log (
    log_id             bigserial PRIMARY KEY,
    entity_id          text NOT NULL,
    feature_timestamp  timestamptz NOT NULL,
    materialized_at    timestamptz NOT NULL DEFAULT now(),
    target             text NOT NULL DEFAULT 'redis'
);

-- ---------------------------------------------------------------------------
-- Upsert one entity. Older events can never overwrite newer feature values.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fs.upsert_features(
    p_entity_id text,
    p_features jsonb,
    p_timestamp timestamptz DEFAULT now(),
    p_event_id text DEFAULT NULL
) RETURNS void
LANGUAGE plpgsql AS $$
BEGIN
    -- Idempotency: a replayed event must not mutate the current feature row.
    IF p_event_id IS NOT NULL AND EXISTS (
        SELECT 1 FROM fs.patient_features_history WHERE event_id = p_event_id
    ) THEN
        RETURN;
    END IF;

    INSERT INTO fs.patient_features_history (entity_id, payload, feature_timestamp, event_id)
    VALUES (p_entity_id, p_features, p_timestamp, p_event_id)
    ON CONFLICT (event_id) DO NOTHING;

    INSERT INTO fs.patient_features AS t (
        entity_id, age, gender_male, rf, anti_ccp, ana, anti_dsdna, c3, c4,
        payload, feature_timestamp, updated_at
    ) VALUES (
        p_entity_id,
        (p_features ->> 'age')::double precision,
        (p_features ->> 'gender_male')::double precision,
        (p_features ->> 'rf')::double precision,
        (p_features ->> 'anti_ccp')::double precision,
        (p_features ->> 'ana')::double precision,
        (p_features ->> 'anti_dsdna')::double precision,
        (p_features ->> 'c3')::double precision,
        (p_features ->> 'c4')::double precision,
        p_features, p_timestamp, now()
    )
    ON CONFLICT (entity_id) DO UPDATE SET
        age = EXCLUDED.age,
        gender_male = EXCLUDED.gender_male,
        rf = EXCLUDED.rf,
        anti_ccp = EXCLUDED.anti_ccp,
        ana = EXCLUDED.ana,
        anti_dsdna = EXCLUDED.anti_dsdna,
        c3 = EXCLUDED.c3,
        c4 = EXCLUDED.c4,
        payload = EXCLUDED.payload,
        feature_timestamp = EXCLUDED.feature_timestamp,
        updated_at = now()
    WHERE t.feature_timestamp <= EXCLUDED.feature_timestamp;
END;
$$;

-- ---------------------------------------------------------------------------
-- Point-in-time lookup: latest payload with timestamp <= requested instant.
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fs.get_features_as_of(
    p_entity_id text,
    p_ts timestamptz
) RETURNS jsonb
LANGUAGE sql STABLE AS $$
    SELECT payload
    FROM fs.patient_features_history
    WHERE entity_id = p_entity_id
      AND feature_timestamp <= p_ts
    ORDER BY feature_timestamp DESC
    LIMIT 1;
$$;

-- ---------------------------------------------------------------------------
-- Backfill the feature store from features.patient_features (idempotent).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fs.backfill(p_schema text DEFAULT 'features')
RETURNS integer
LANGUAGE plpgsql AS $$
DECLARE
    v_count integer := 0;
BEGIN
    INSERT INTO fs.patient_features_history (entity_id, payload, feature_timestamp)
    SELECT patient_id,
           to_jsonb(f) - 'patient_id' - 'split' - 'feature_timestamp',
           feature_timestamp
    FROM features.patient_features f
    WHERE NOT EXISTS (
        SELECT 1 FROM fs.patient_features_history h
        WHERE h.entity_id = f.patient_id AND h.feature_timestamp = f.feature_timestamp
    );

    INSERT INTO fs.patient_features AS t (
        entity_id, age, gender_male, rf, anti_ccp, ana, anti_dsdna, c3, c4,
        payload, feature_timestamp, updated_at
    )
    SELECT DISTINCT ON (h.entity_id)
        h.entity_id,
        (h.payload ->> 'age')::double precision,
        (h.payload ->> 'gender_male')::double precision,
        (h.payload ->> 'rf')::double precision,
        (h.payload ->> 'anti_ccp')::double precision,
        (h.payload ->> 'ana')::double precision,
        (h.payload ->> 'anti_dsdna')::double precision,
        (h.payload ->> 'c3')::double precision,
        (h.payload ->> 'c4')::double precision,
        h.payload, h.feature_timestamp, now()
    FROM fs.patient_features_history h
    ORDER BY h.entity_id, h.feature_timestamp DESC
    ON CONFLICT (entity_id) DO UPDATE SET
        age = EXCLUDED.age,
        gender_male = EXCLUDED.gender_male,
        rf = EXCLUDED.rf,
        anti_ccp = EXCLUDED.anti_ccp,
        ana = EXCLUDED.ana,
        anti_dsdna = EXCLUDED.anti_dsdna,
        c3 = EXCLUDED.c3,
        c4 = EXCLUDED.c4,
        payload = EXCLUDED.payload,
        feature_timestamp = EXCLUDED.feature_timestamp,
        updated_at = now()
    WHERE t.feature_timestamp <= EXCLUDED.feature_timestamp;

    GET DIAGNOSTICS v_count = ROW_COUNT;
    RETURN v_count;
END;
$$;

-- ---------------------------------------------------------------------------
-- Materialisation payload for the online store (Redis is written by the
-- Python FeatureStore, which consumes this function's result).
-- ---------------------------------------------------------------------------
CREATE OR REPLACE FUNCTION fs.materialize(p_entity_ids text[] DEFAULT NULL)
RETURNS TABLE (entity_id text, payload jsonb, feature_timestamp timestamptz)
LANGUAGE plpgsql AS $$
BEGIN
    RETURN QUERY
    SELECT f.entity_id, f.payload, f.feature_timestamp
    FROM fs.patient_features f
    WHERE p_entity_ids IS NULL OR f.entity_id = ANY (p_entity_ids);

    INSERT INTO fs.materialization_log (entity_id, feature_timestamp)
    SELECT f.entity_id, f.feature_timestamp
    FROM fs.patient_features f
    WHERE p_entity_ids IS NULL OR f.entity_id = ANY (p_entity_ids);
END;
$$;
