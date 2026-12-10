# Чек-лист соответствия требованиям аттестации

Проект: **rheuma-dx** · вариант «Здравоохранение» · обязательные блоки 1–3 (60 б.) + дополнительные 4–6 (40 б.).

Статусы: ✅ выполнено и проверено · ⚠️ выполнено частично / с ограничением · ❌ не достигнуто.

## Обязательные блоки

| Блок | Требование | Где реализовано | Статус | Доказательство |
|---|---|---|---|---|
| 1.1 | Бизнес-задача, ML/бизнес-метрики, FR/NFR с обоснованием | `docs/requirements.md` | ✅ | 12 FR, 10 NFR, формулы метрик, матрица рисков |
| 1.2 | Архитектурная диаграмма: источники, хранилища, обработка, ML, API, мониторинг | `docs/architecture.png`, `docs/architecture.md` | ✅ | генерируется `scripts/build_architecture.py` |
| 1.3 | ≥3 гипотезы, ≥1 не опровергнута, A/B-план с методологией и champion-моделью | `docs/experiments.md`, `docs/ab_test_plan.md`, `docs/ab_test_results.md`, `artifacts/hypotheses.json` | ✅ | H1 и H4 не опровергнуты; McNemar n≈680; champion LogReg; offline A/B: Δ macro-recall +1.93 п.п., top-3 p=0.002 |
| 2.1 | Загрузка в PostgreSQL, EDA, очистка, кодирование, производные признаки | `src/data/load_raw.py`, `notebooks/01_data_preparation.ipynb`, `src/data/preprocessing.py` | ✅ | 12 085 строк в `raw.patients`; 0 дубликатов; 6 производных признаков |
| 2.2 | 4 слоя raw/cleaned/features/enriched, идемпотентный ETL | `sql/schema.sql`, `sql/layers.sql`, `src/etl_pipeline.py` | ✅ | `artifacts/etl_quality.json` = PASS |
| 3.1 | Baseline на 7 классах, метрики, анализ ошибок | `src/models/train_baseline.py`, `notebooks/02_baseline_model.ipynb` | ✅ | test macro-F1 0.7913, recall 0.8244 |
| 3.2 | ≥3 доп. алгоритма, CV + подбор гиперпараметров, сравнение стратегий пропусков | `src/models/train_experiments.py`, `notebooks/03_model_experiments.ipynb` | ✅ | 5 алгоритмов, Optuna 8 trials, таблица + imputation comparison |
| 3.3 | Финальная модель, пороги, модель-карта, артефакты, lock-файл, loader с проверкой | `src/models/train_final.py`, `src/models/improve_final.py`, `src/models/predict.py`, `docs/model_card.md` | ⚠️ | XGBoost 1.1.0: macro-recall 0.8436, FPR 0.0267, top-3 recall 0.9997, p95 10.1 мс, SHA-256; **не достигнуты** per-class recall АС (0.696) и строгий max-EO |

## Дополнительные блоки

| Блок | Требование | Где реализовано | Статус | Доказательство |
|---|---|---|---|---|
| 4.1 | Offline FS (Postgres, ≥5 признаков, SQL-функции), online Redis, Python API, материализация, web-scraping | `sql/feature_store.sql`, `src/features/feature_store.py`, `src/features/materialize.py`, `src/data/scrape_enrichment.py` | ✅ | 8 типизированных признаков + JSONB; `upsert_features`, `get_features_as_of`, `backfill`, `materialize`; 12 085 сущностей в Redis; 12/12 антител обогащены Wikipedia, ETL `auto` → enriched CSV, fallback CSV |
| 4.2 | Kafka: инфраструктура, producer (retries, async), consumer (group.id, атомарность offset, дедуп) | `src/streaming/*`, `deployment/docker-compose.yml`, `scripts/smoke_test.sh` | ✅ | Kafka KRaft поднята, топики созданы; прогон 30 событий сверен с прямой моделью; lag 20, DLQ 69; Schema Registry ids 1/2; DLQ-обработка реализована |
| 5.1 | FastAPI с валидацией, тестами, OpenAPI, метриками | `src/api/*`, `tests/integration/test_api.py` | ✅ | `/predict`, `/predict/batch`, `/health`, `/model/info`, `/features/{id}`, `/metrics`; smoke test пройден (< 40 мс); prediction_set в ответе |
| 5.2 | Docker + Compose для всего проекта, healthchecks | `deployment/Dockerfile.api`, `deployment/Dockerfile.etl`, `deployment/docker-compose.yml` | ✅ | postgres/redis/kafka/api/etl/producer/consumer/prometheus, healthchecks, volumes |
| 6.1 | Unit + integration тесты, покрытие > 60% | `tests/`, `artifacts/coverage/` | ✅ | **70.2%**, 193 passed, интеграционные с реальными Postgres/Redis/Kafka + Playwright e2e |
| 6.2 | README, .gitignore, документация, разные коммиты | `README.md`, `.gitignore`, `docs/`, git history | ✅ | conventional commits по фазам |

## Артефакты сдачи

| Артефакт | Путь | Статус |
|---|---|---|
| GitHub-репозиторий (локальная история) | `.git` (main), 20+ фазовых коммитов | ✅ |
| PDF-отчёт 5–15 стр. | `docs/report.pdf` (**9 страниц**) + `docs/report.md` | ✅ |
| Презентация 10–15 слайдов | `docs/presentation.pptx` / `docs/presentation.pdf` (**15 слайдов**) + `docs/presentation.md` | ✅ |
| Сценарий защиты 7 мин + Q&A | `docs/defense_script.md` | ✅ |

## Фактические метрики финальной модели (test, n = 1 813)

| Метрика | Значение | Цель | Статус |
|---|---|---|---|
| Macro-recall | **0.8436** | ≥ 0.80 | ✅ |
| Macro-F1 | 0.8379 | — | — |
| Macro-FPR | **0.0267** | < 0.20 | ✅ |
| Control FPR | 0.0115 | < 0.20 | ✅ |
| ROC-AUC OvR | 0.9884 | — | — |
| PR-AUC | 0.9414 | — | — |
| Top-3 recall (macro) | **0.9997** | — | — |
| Conformal-покрытие (α=0.10, Mondrian) | 0.9112 | ≈ 0.90 | ✅ |
| p95 latency (с SHAP) | **10.1 мс** | < 300 мс | ✅ |
| Recall АС (худший класс) | 0.6959 | ≥ 0.75 | ❌ |
| Max EO diff (пол) | 0.1108 | ≤ 0.10 | ❌ |
| Macro EO diff (пол) | 0.0598 | ≤ 0.10 | ✅ |
| Max EO diff (возраст) | 0.1202 | ≤ 0.10 | ❌ |
| Macro EO diff (возраст) | 0.0765 | ≤ 0.10 | ✅ |

## Известные ограничения

- Один центр, внешняя валидация не проведена.
- Возможная циркулярность разметки (HLA-B27 у 54.5% контролей; антитела почти детерминированно соответствуют классам) → метрики могут быть оптимистичны.
- Recall АС 0.696 ниже целевого (top-3 recall для АС = 1.000); precision РеА 0.617.
- Fairness по строгому max не выполнена (0.111/0.120); macro-версии (0.060/0.077) в пределах 0.10, bootstrap-CI широкие. Групповые пороги по полу требуют юридической проверки.
- Нет проспективного A/B и регуляторной сертификации; модель — CDSS-прототип.
- Публичная версия числовых значений обрезана по диапазону.
