-- Analytical queries used in the report / notebooks.
-- Each query is self-contained and runnable with psql -f on a populated DB.

-- 1. Class distribution and share -------------------------------------------
SELECT disease,
       count(*) AS n,
       round(100.0 * count(*) / sum(count(*)) OVER (), 2) AS share_pct
FROM features.patient_features
GROUP BY disease
ORDER BY n DESC;

-- 2. Missing rate per laboratory column -------------------------------------
SELECT 'esr' AS column_name, avg((esr IS NULL)::int) AS missing_rate FROM features.patient_features
UNION ALL SELECT 'crp', avg((crp IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'rf', avg((rf IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'anti_ccp', avg((anti_ccp IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'hla_b27', avg((hla_b27 IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'ana', avg((ana IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'anti_ro', avg((anti_ro IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'anti_la', avg((anti_la IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'anti_dsdna', avg((anti_dsdna IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'anti_sm', avg((anti_sm IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'c3', avg((c3 IS NULL)::int) FROM features.patient_features
UNION ALL SELECT 'c4', avg((c4 IS NULL)::int) FROM features.patient_features
ORDER BY missing_rate DESC;

-- 3. Mean laboratory values per disease -------------------------------------
SELECT disease,
       count(*) AS n,
       round(avg(esr)::numeric, 2) AS esr_mean,
       round(avg(crp)::numeric, 2) AS crp_mean,
       round(avg(rf)::numeric, 2) AS rf_mean,
       round(avg(anti_ccp)::numeric, 2) AS anti_ccp_mean,
       round(avg(c3)::numeric, 2) AS c3_mean,
       round(avg(c4)::numeric, 2) AS c4_mean
FROM features.patient_features
GROUP BY disease
ORDER BY n DESC;

-- 4. Split sizes -------------------------------------------------------------
SELECT split, count(*) AS n FROM features.patient_features GROUP BY split ORDER BY split;

-- 5. Autoantibody positivity rate by disease (complete cases only) ----------
SELECT disease,
       round(avg(ana)::numeric, 3) AS ana_pos,
       round(avg(anti_dsdna)::numeric, 3) AS dsdna_pos,
       round(avg(anti_ro)::numeric, 3) AS ro_pos,
       round(avg(anti_la)::numeric, 3) AS la_pos,
       round(avg(anti_sm)::numeric, 3) AS sm_pos,
       round(avg(hla_b27)::numeric, 3) AS hla_b27_pos
FROM features.patient_features
GROUP BY disease
ORDER BY disease;

-- 6. Top-3 predictions for the most recent events ----------------------------
SELECT p.patient_id, p.predicted_class, p.urgent, p.model_version,
       jsonb_array_elements(p.top3) AS ranked_diagnosis
FROM predictions.patient_predictions p
ORDER BY p.created_at DESC
LIMIT 20;

-- 7. Per-class recall from stored predictions -------------------------------
SELECT true_class,
       count(*) FILTER (WHERE predicted_class = true_class)::numeric / nullif(count(*), 0) AS recall,
       count(*) AS n
FROM predictions.patient_predictions
WHERE true_class IS NOT NULL
GROUP BY true_class
ORDER BY true_class;

-- 8. Fairness slice: recall by sex for each predicted class ----------------
SELECT CASE WHEN f.gender_male = 1 THEN 'Male' ELSE 'Female' END AS gender,
       p.true_class,
       count(*) FILTER (WHERE p.predicted_class = p.true_class)::numeric / nullif(count(*), 0) AS recall,
       count(*) AS n
FROM predictions.patient_predictions p
JOIN features.patient_features f USING (patient_id)
WHERE p.true_class IS NOT NULL
GROUP BY f.gender_male, p.true_class
ORDER BY p.true_class, gender;

-- 9. Point-in-time feature lookup example -----------------------------------
SELECT fs.get_features_as_of('P000001', now()) AS features_now,
       fs.get_features_as_of('P000001', now() - interval '1 day') AS features_yesterday;

-- 10. Data-quality guard: impossible values ---------------------------------
SELECT count(*) FILTER (WHERE age < 18 OR age > 100) AS bad_age,
       count(*) FILTER (WHERE esr < 0 OR crp < 0) AS negative_labs,
       count(*) FILTER (WHERE disease IS NULL) AS missing_target
FROM features.patient_features;
