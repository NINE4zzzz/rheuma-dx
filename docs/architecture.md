# Архитектура решения rheuma-dx

![Архитектура системы](architecture.png)

Диаграмма сгенерирована скриптом `scripts/build_architecture.py` (matplotlib, без внешнего Graphviz) и лежит в `docs/architecture.png`.

---

## 1. Контекст

```
 Врач-ревматолог / ЛИС ──(лабораторная панель)──► rheuma-dx ──(top-3, объяснения, urgent)──► Врач / UI
                                                   │
                                                   └──(метрики, логи)──► Prometheus / Grafana
```

Система принимает лабораторную панель, возвращает ранжированный дифференциальный диагноз с объяснениями. Она не ставит диагноз автоматически.

## 2. Контейнеры и компоненты

### 2.1 Источники данных
- **Excel-датасет** (Data in Brief, PMC12152559) — 12 085 записей, 14 признаков, 7 классов, CC0.
- **ЛИС/EMR (перспектива)** — поток HL7/FHIR от лабораторной системы.
- **Публичные справочники** (Wikipedia/MedlinePlus) — обогащение `enriched` (12/12 антител) с обязательным fallback на `data/reference/antibody_associations.csv`.

### 2.2 Приём и обработка
- `src/data/load_raw.py` — Excel → `raw.patients` (openpyxl + SQLAlchemy), с `raw_row_id` для стабильного порядка.
- `src/etl_pipeline.py` — идемпотентный ETL: `raw → cleaned → features → enriched`, проверки качества, backfill feature store.
- Kafka producer/consumer — потоковая ветка: события `lab.results.raw`, обработка, запись в Postgres/Redis, commit offset после записи.

### 2.3 Хранилища
| Компонент | Назначение |
|---|---|
| PostgreSQL 16 | Слои `raw/cleaned/features/enriched`, feature store (`fs`), таблица предсказаний |
| Redis 7 | Online feature store, TTL 3600 c, LRU-политика |
| Kafka 3.9 (KRaft) | Топики `lab.results.raw`, `lab.results.features`, `predictions`, `lab.results.dlq` |

### 2.4 ML-платформа
- Обучение: `train_baseline.py`, `train_experiments.py` (Optuna, 5-fold CV), `train_final.py` (XGBoost, калибровка, пороги, SHAP, fairness).
- Проверка гипотез: `hypotheses.py` (10-fold CV, Wilcoxon).
- Реестр артефактов: `artifacts/model.joblib` + `model.sha256`, `metrics.json`, `best_params.json`, `requirements-lock.txt`.

### 2.5 Serving
- FastAPI: `POST /predict`, `POST /predict/batch`, `GET /health`, `GET /model/info`, `GET /features/{id}`, `GET /metrics`.
- Загрузчик модели проверяет SHA-256, применяет температурную калибровку и пороги, считает SHAP.
- Prometheus-метрики: запросы, латентность, предсказания, urgent, загрузка модели.

### 2.6 Мониторинг и управление
- Prometheus + (перспектива) Grafana, алерты на дрейф и латентность.
- A/B shadow-режим: champion LogReg vs challenger XGBoost (`docs/ab_test_plan.md`).
- Аудит: модель-карта, fairness-отчёт, data lineage (raw → features → predictions).

## 3. Поток данных

```
Excel ─► raw.patients ─► cleaned.patients ─► features.patient_features ─► fs.patient_features ─► Redis
                                                   │                                         │
                                                   ▼                                         ▼
                                              training (LR/RF/LGBM/XGB/SVM/MLP)        FastAPI /predict
                                                   │                                         │
                                                   ▼                                         ▼
                                            artifacts/model.joblib ─────────────────► top-3 + SHAP + urgent
                                                   │
                                                   ▼
                                          Prometheus / metrics.json / report
```

Потоковая ветка: `features.patient_features` → producer → Kafka → consumer → `predictions.patient_predictions` + `fs.upsert_features` + Redis; offset коммитится только после успешной записи.

## 4. Ключевые проектные решения (ADR)

| # | Решение | Альтернативы | Обоснование |
|---|---|---|---|
| ADR-1 | XGBoost как финальная модель | LightGBM, RF, LogReg | Лучшее качество на валидации (macro-F1 0.8492 против 0.8388 у LightGBM), нативная обработка NaN, быстрая SHAP-объяснимость, малая латентность. |
| ADR-2 | Пороговые правила (cost-sensitive) вместо чистого argmax | argmax, sample weights | Позволяет целенаправленно поднять recall в рамках FPR-ограничения. |
| ADR-3 | Postgres + Redis для feature store | DynamoDB, ClickHouse | Локально воспроизводимо в Docker, point-in-time через SQL, Redis — низкая латентность. |
| ADR-4 | Kafka KRaft (без ZooKeeper) | Pulsar, RabbitMQ | Проще инфраструктура, стандартная модель consumer group с ручным commit. |
| ADR-5 | Один joblib-bundle с метаданными и хэшем | MLflow-реестр | Минимальные зависимости, офлайн-воспроизводимость; MLflow оставлен как перспектива. |
| ADR-6 | Стратифицированный split до импутации | CV-сэмплинг после обработки | Исключает утечку данных. |

## 5. Безопасность и соответствие

- Нет прямых идентификаторов: `patient_id` генерируется заново.
- PII не пишется в логи; request-id, а не данные пациента.
- API валидирует диапазоны; контейнер работает под non-root.
- Модель хранится с контрольной суммой, загрузка проверяет целостность.
- Система позиционируется как CDSS: требуется подтверждение врача.

## 6. Развёртывание

```
deployment/
├── Dockerfile.api      # multi-stage, non-root, healthcheck
├── Dockerfile.etl
├── docker-compose.yml  # postgres, redis, kafka(KRaft), api, etl, producer, consumer, prometheus
└── prometheus/prometheus.yml
```

Поднятие: `docker compose -f deployment/docker-compose.yml up -d postgres redis kafka`. Полный стек: `make up && make etl && make api`.

> Примечание: на машине разработки порт 5432 занят нативным PostgreSQL 18, поэтому контейнер Postgres проброшен на **5433** (внутри compose-сети используется `postgres:5432`).

## 7. Масштабирование и перспективы

- API stateless → горизонтальное масштабирование за балансировщиком.
- Feature store: Redis Cluster при росте нагрузки; offline — партиционирование по времени.
- Kafka: 3 партиции на топик, consumer group масштабируется до 3 экземпляров.
- Перспективы: MLflow-реестр, Grafana, Evidently для дрейфа, FHIR-адаптер, внешняя валидация на другом центре.
