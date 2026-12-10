# Мониторинг

## Что есть

- **API-метрики** (`/metrics`): запросы, латентность, распределение предсказаний, urgent, abstain, размер conformal-набора, top-1 confidence, загруженность модели.
- **Drift-отчёт**: PSI и KS по каждому признаку.
- **Kafka-мониторинг**: лаг consumer group и глубина DLQ.
- **Prometheus-алерты**: ошибки, латентность, urgent-всплеск, abstain, дрейф, Kafka lag, DLQ.
- **Grafana-дашборд**: `deployment/grafana/dashboards/rheuma-dx.json`.

## Запуск

```powershell
# Prometheus + Grafana
docker compose -f deployment/docker-compose.yml --profile monitoring up -d prometheus grafana
# Prometheus: http://localhost:9090 · Grafana: http://localhost:3000 (admin / admin)
```

## Drift

```powershell
python -m src.monitoring.drift --reference data/processed/train.csv `
  --current data/processed/test.csv --output artifacts/drift_report.json `
  --prometheus-textfile artifacts/drift.prom
```

Пороговые значения: PSI < 0.10 — стабильно, 0.10–0.20 — предупреждение, ≥ 0.20 — дрейф. `drift.prom` можно отдавать node_exporter textfile collector или pushgateway.

## Kafka lag и DLQ

```powershell
python -m src.monitoring.kafka_lag --group rheuma-consumer `
  --topic lab.results.raw --dlq-topic lab.results.dlq `
  --prometheus-textfile artifacts/kafka_lag.prom
```

## Метрики в текстовом виде

```text
rheuma_api_requests_total
rheuma_api_request_latency_seconds
rheuma_predictions_total
rheuma_urgent_predictions_total
rheuma_abstain_predictions_total
rheuma_prediction_set_size
rheuma_top1_confidence
rheuma_drift_max_psi
rheuma_kafka_consumer_lag_total
rheuma_kafka_dlq_depth
```

Запуск drift/Kafka-экспортёров по расписанию (cron/планировщик) пока не автоматизирован: это следующий шаг для production.
