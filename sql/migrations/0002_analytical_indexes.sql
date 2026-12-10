-- Analytical indexes that were not part of the baseline schema.
CREATE INDEX IF NOT EXISTS ix_predictions_true_class
    ON predictions.patient_predictions (true_class);

CREATE INDEX IF NOT EXISTS ix_cleaned_disease
    ON cleaned.patients (disease);

CREATE INDEX IF NOT EXISTS ix_raw_disease
    ON raw.patients (disease);
