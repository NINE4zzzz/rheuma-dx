# Shadow A/B: runbook

## Назначение

Champion (LogReg) и challenger (XGBoost) скорируют один и тот же случай, но врачу показывается только одна модель. Пары сохраняются в `shadow.prediction_pairs`, исход - из EMR. Это позволяет проверить безопасность и эффект до рандомизации.

## Компоненты

- `src/ab/shadow.py` - `ShadowScorer`, `ShadowLogger`, анализ пар.
- `src/ab/sequential.py` - точный McNemar и O'Brien-Fleming alpha-spending.
- `sql/migrations/0001_shadow_predictions.sql` - таблица пар.

## Симуляция на тесте

```powershell
$env:PYTHONPATH='.'
python -m src.ab.shadow --simulate
```

Результат: `artifacts/shadow_ab_simulation.json`, `docs/shadow_ab_simulation.md`. В симуляции champion и challenger сравниваются на одних и тех же 1813 случаях; top-3 hit 0.9939 vs 0.9994, McNemar p = 0.00195 в пользу challenger, последовательный тест останавливается на 50% выборки.

> Это симуляция, а не проспективный A/B. Она проверяет код и статистику, но не clinician acceptance.

## Production-порядок

1. Развернуть shadow-worker, который получает encounter, вызывает обе модели и пишет пару.
2. Из EMR подтягивать финальный подтверждённый диагноз: `ShadowLogger.record_outcome(event_id, true_class)`.
3. Еженедельно запускать `python -m src.ab.shadow --analyze-only` и смотреть:
   - McNemar top-1 и top-3;
   - `alpha_spent` на 50% и 100% информации;
   - urgent precision и clinician acceptance (нужны данные врача);
   - guardrails FPR/латентность/fairness.
4. Остановка: p ниже границы на промежуточном анализе (польза/вред), либо 6 недель, либо нарушение guardrail.

## Приватность

В таблицу пишутся `patient_id` и модельные выходы, без лабораторных значений и ПДн. Доступ к схеме `shadow` должен быть ограничен ролью аналитика.
