-- Retention helpers: call from a scheduled job with an explicit horizon.
CREATE OR REPLACE FUNCTION predictions.prune_old_predictions(p_days integer DEFAULT 365)
RETURNS bigint
LANGUAGE plpgsql
AS $$
DECLARE
    deleted bigint;
BEGIN
    DELETE FROM predictions.patient_predictions
    WHERE created_at < now() - make_interval(days => p_days);
    GET DIAGNOSTICS deleted = ROW_COUNT;
    RETURN deleted;
END;
$$;

CREATE OR REPLACE FUNCTION fs.prune_history(p_days integer DEFAULT 365)
RETURNS bigint
LANGUAGE plpgsql
AS $$
DECLARE
    deleted bigint;
BEGIN
    DELETE FROM fs.patient_features_history
    WHERE created_at < now() - make_interval(days => p_days);
    GET DIAGNOSTICS deleted = ROW_COUNT;
    RETURN deleted;
END;
$$;

CREATE OR REPLACE FUNCTION shadow.prune_prediction_pairs(p_days integer DEFAULT 365)
RETURNS bigint
LANGUAGE plpgsql
AS $$
DECLARE
    deleted bigint;
BEGIN
    DELETE FROM shadow.prediction_pairs
    WHERE created_at < now() - make_interval(days => p_days);
    GET DIAGNOSTICS deleted = ROW_COUNT;
    RETURN deleted;
END;
$$;
