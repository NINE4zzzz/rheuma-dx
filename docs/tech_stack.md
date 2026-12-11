# Технологический стек rheuma-dx

**Назначение файла:** изучить, из каких инструментов собран проект, зачем каждый нужен и с чего начать, если хочется переобучить модель, доработать API, расширить UI, добавить мониторинг или подготовить сдачу.

**Версия проекта:** модель `1.2.0` · Python `3.11.15` · датасет: 12 085 записей, 14 признаков, 7 классов.

---

## 1. Коротко о проекте

rheuma-dx — CDSS-прототип для дифференциальной диагностики ревматических и аутоиммунных заболеваний по лабораторной панели. На входе 14 показателей + возраст и пол, на выходе top-3 диагноза с вероятностями, SHAP-объяснение, conformal-набор, флаг срочности и зона abstain. Есть веб-интерфейс EN/RU, REST API, feature store, Kafka-поток и мониторинг.

---

## 2. Стек по слоям

| Слой | Инструменты |
|---|---|
| Язык и окружение | Python 3.11, `uv`, venv, `requirements*.txt`, `uv.lock`, `pyproject.toml` |
| Данные и EDA | pandas, numpy, openpyxl, scipy, matplotlib, Jupyter Notebook |
| ML | scikit-learn, XGBoost, LightGBM, Optuna, SHAP, joblib |
| Хранение | PostgreSQL 16, Redis 7, SQLAlchemy, psycopg2 |
| Потоковая обработка | Apache Kafka 3.9 (KRaft), kafka-python, Confluent Schema Registry |
| Serving | FastAPI, Pydantic v2, Uvicorn, Prometheus Client |
| UI | HTML, CSS, vanilla JavaScript |
| Мониторинг | Prometheus, Alertmanager, Grafana, PSI/KS drift |
| Контейнеризация | Docker, Docker Compose |
| Тесты | pytest, pytest-cov, coverage.py, Playwright (e2e), httpx, ruff, mypy, pre-commit, pip-audit |
| Документация | Markdown, ReportLab (PDF), python-pptx (PPTX) |
| Версионирование | Git, GitHub (remote ещё не настроен) |

---

## 3. Основные зависимости и их роли

Версии взяты из `requirements-lock.txt` (сгенерирован `uv pip compile requirements.txt`).

| Пакет | Версия | Роль |
|---|---:|---|
| `pandas` | 3.1.2 | Таблицы, ETL, feature engineering, анализ |
| `numpy` | 2.4.6 | Числовые массивы, вероятности, bootstrap |
| `scipy` | 1.17.1 | Wilcoxon, McNemar, KS-тест, работа с распределениями |
| `openpyxl` | 3.1.5 | Чтение исходного Excel |
| `lxml` | 6.2.1 | Разбор HTML при web-scraping |
| `scikit-learn` | 1.9.1 | Baseline LogReg, RF/SVM/MLP, Pipeline, метрики, CV, isotonic |
| `lightgbm` | 4.7.0 | Challenger-модель в экспериментах/ансамбле |
| `xgboost` | 3.2.0 | Финальная модель |
| `optuna` | 5.1.0 | Подбор гиперпараметров |
| `shap` | 0.51.0 | Глобальные и локальные объяснения |
| `sqlalchemy` | 2.1.10 | Доступ к PostgreSQL |
| `psycopg2-binary` | 2.9.13 | Драйвер PostgreSQL |
| `redis` | 8.2.0 | Online feature store |
| `kafka-python` | 3.0.13 | Producer, consumer, admin |
| `fastapi` | 0.165.2 | REST API |
| `uvicorn` | 0.55.0 | ASGI-сервер |
| `pydantic` | 2.14.4 | Валидация запросов/ответов |
| `httpx` | 0.29.0 | TestClient, Schema Registry-клиент, load test |
| `prometheus-client` | 0.26.0 | Метрики API |
| `matplotlib` | 3.11.2 | Графики, архитектурная схема, SHAP, калибровка |
| `python-pptx` | 1.0.2 | Презентация PPTX |
| `reportlab` | 5.1.3 | PDF-отчёт |
| `joblib` | 1.6.0 | Сериализация модели |
| `python-dotenv` | 1.2.4 | Загрузка `.env` |

**Dev-зависимости:** `pytest`, `pytest-cov`, `playwright` (1.65.3 + Chromium), `ruff`, `mypy`, `pre-commit`, `pip-audit`, `tabulate` (нужен `DataFrame.to_markdown` в скриптах отчётности).

**Версионирование данных:** DVC (`dvc init`, `data/processed.dvc`); remote настраивается пользователем.

**Инфраструктурные образы:** `postgres:16-alpine`, `redis:7-alpine`, `apache/kafka:3.9.0`, `confluentinc/cp-schema-registry:7.7.1`, `prom/prometheus:v2.55.1`, `prom/alertmanager:v0.27.0`, `grafana/grafana:11.3.0`.

---

## 4. Карта репозитория

```
Проект по умолчанию/
├── README.md                    # обзор, метрики, быстрый старт
├── pyproject.toml               # пакет, pytest/ruff/black/coverage
├── requirements.txt             # runtime-зависимости
├── requirements-dev.txt         # pytest, coverage, playwright
├── requirements-lock.txt        # зафиксированные версии
├── .env.example                 # переменные окружения
├── .gitignore / .gitattributes
├── data/
│   ├── raw/                     # исходный Excel (не коммитится)
│   ├── processed/               # train/val/test, prepared (генерируется)
│   ├── samples/                 # пример запроса API
│   └── reference/               # справочник антител + scraped enrichment
├── sql/
│   ├── schema.sql               # схемы
│   ├── layers.sql               # raw/cleaned/features/enriched/predictions
│   ├── feature_store.sql        # офлайн-хранилище и SQL-функции
│   ├── queries.sql              # аналитические запросы
│   └── migrations/              # версионируемые миграции
├── notebooks/                   # 01_data_preparation … 04_final_model
├── src/
│   ├── data/                    # load_raw, preprocessing, make_dataset, scraping, contracts
│   ├── models/                  # baseline, experiments, final, improve, predict, ab_test, conformal…
│   ├── features/                # feature_store, materialize
│   ├── api/                     # main, schemas, deps, metrics, static/
│   ├── streaming/               # producer, consumer, topics, schemas, schema_registry
│   ├── monitoring/              # drift, kafka_lag
│   ├── ab/                      # shadow A/B, sequential analysis
│   ├── db/                      # migration runner
│   ├── utils/                   # io, logging, seeds, artifacts
│   └── etl_pipeline.py
├── tests/
│   ├── unit/                    # быстрые unit-тесты
│   ├── integration/             # API, Postgres/Redis, Kafka, миграции
│   └── e2e/                     # Playwright UI
├── deployment/
│   ├── Dockerfile.api
│   ├── Dockerfile.etl
│   ├── docker-compose.yml
│   ├── prometheus/              # prometheus.yml + alerts.yml
│   └── grafana/                 # provisioning + dashboard JSON
├── schemas/                     # JSON Schema событий
├── scripts/                     # build_report, build_slides, load_test, manifest, release
├── artifacts/                   # model.joblib, metrics, audits, manifest
└── docs/                        # требования, архитектура, model card, отчёты
```

---

## 5. Поток данных

```
Excel ─► raw.patients ─► cleaned.patients ─► features.patient_features
                                                   │
                                                   ├─► fs.patient_features ─► Redis
                                                   │
                                                   ├─► обучение (LogReg/RF/LGBM/XGB/SVM/MLP)
                                                   │        └─► artifacts/model.joblib ─► FastAPI ─► UI
                                                   │
                                                   └─► Kafka producer ─► lab.results.raw
                                                              └─► consumer ─► predictions + FS + Redis + DLQ
                                                                                    │
                                                                              Prometheus ─► Grafana
```

---

## 6. Шпаргалка команд

Все команды выполняются из корня проекта.

```powershell
# 1. Окружение
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env

# 2. Инфраструктура
docker compose -f deployment/docker-compose.yml up -d postgres redis kafka kafka-init
docker compose -f deployment/docker-compose.yml --profile schema up -d schema-registry
docker compose -f deployment/docker-compose.yml --profile monitoring up -d prometheus grafana

# 3. Данные и ETL
$env:PYTHONPATH='.'
.venv\Scripts\python.exe -m src.data.load_raw
.venv\Scripts\python.exe -m src.etl_pipeline --init
.venv\Scripts\python.exe -m src.features.materialize
.venv\Scripts\python.exe -m src.data.make_dataset

# 4. Обучение (полный цикл долгий)
.venv\Scripts\python.exe -m src.models.train_baseline
.venv\Scripts\python.exe -m src.models.train_experiments
.venv\Scripts\python.exe -m src.models.train_final
.venv\Scripts\python.exe -m src.models.improve_final
.venv\Scripts\python.exe -m src.models.postprocessing --apply

# 5. API и UI
docker compose -f deployment/docker-compose.yml up -d --build api
# или локально:
.venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8000

# 6. Тесты
$env:RUN_INTEGRATION='1'; $env:RUN_E2E='1'
.venv\Scripts\python.exe -m pytest --cov=src

# 7. Аналитика
.venv\Scripts\python.exe -m src.models.ab_test
.venv\Scripts\python.exe -m src.ab.shadow --simulate
.venv\Scripts\python.exe -m src.models.rare_experiment --trials 20
.venv\Scripts\python.exe -m src.monitoring.drift
.venv\Scripts\python.exe -m src.monitoring.kafka_lag
.venv\Scripts\python.exe -m src.db.migrate --status
.venv\Scripts\python.exe scripts\load_test.py --requests 50 --concurrency 5

# 8. Упаковка и документы
.venv\Scripts\python.exe scripts\build_manifest.py
.venv\Scripts\python.exe scripts\package_release.py
.venv\Scripts\python.exe scripts\build_report.py
.venv\Scripts\python.exe scripts\build_slides.py
```

---

## 7. Переменные окружения

| Переменная | Назначение | Значение по умолчанию |
|---|---|---|
| `DATABASE_URL` | PostgreSQL | `postgresql+psycopg2://rheuma:rheuma@localhost:5433/rheuma` |
| `REDIS_URL` | Redis | `redis://localhost:6379/0` |
| `KAFKA_BOOTSTRAP_SERVERS` | Kafka | `localhost:9092` |
| `KAFKA_TOPIC_RAW` | топик событий | `lab.results.raw` |
| `KAFKA_TOPIC_FEATURES` | топик признаков | `lab.results.features` |
| `KAFKA_TOPIC_PREDICTIONS` | топик предсказаний | `predictions` |
| `KAFKA_TOPIC_DLQ` | dead-letter | `lab.results.dlq` |
| `KAFKA_CONSUMER_GROUP` | consumer group | `rheuma-consumer` |
| `SCHEMA_REGISTRY_URL` | Schema Registry | не задан (локальные схемы) |
| `API_KEY_FILE` / `DATABASE_URL_FILE` / `REDIS_URL_FILE` | Секреты из файла (Docker/K8s secrets) | не заданы |
| `API_KEY` | Если задан, требует `X-API-Key` для `/predict`, `/features`, `/model` | не задан (открыто) |
| `RATE_LIMIT_PER_MINUTE` | Лимит запросов на клиента для защищённых маршрутов | `0` (выключено) |
| `MODEL_PATH` | путь к модели | `artifacts/model.joblib` |
| `RAW_DATA_PATH` | исходный Excel | `data/raw/...xlsx` |
| `RANDOM_SEED` | seed | `42` |
| `OPTUNA_TRIALS` | число trials | `10` |
| `N_CV_FOLDS` | число фолдов | `5` |
| `LOG_LEVEL` | логирование | `INFO` |

Полный список: `.env.example`.

---

## 8. Как использовать стек под свои цели

| Цель | Что использовать |
|---|---|
| Переобучить/улучшить модель | `src/models/train_final.py`, `improve_final.py`, `postprocessing.py`; данные в `data/processed` |
| Проверить гипотезу | `src/models/hypotheses.py`, `docs/experiments.md` |
| Добавить новый признак | `src/data/preprocessing.py` → `sql/layers.sql` → переобучение |
| Сравнить алгоритмы | `src/models/train_experiments.py` (`OPTUNA_TRIALS`, `N_CV_FOLDS`) |
| Понять ошибки модели | `artifacts/error_examples.csv`, `docs/experiments.md`, SHAP в `artifacts/shap` |
| Расширить API | `src/api/main.py`, `schemas.py`, `deps.py`; тесты в `tests/integration/test_api.py` |
| Изменить UI | `src/api/static/index.html`, `css/app.css`, `js/app.js`, `js/i18n.js` |
| Добавить мониторинг | `src/monitoring/`, `deployment/prometheus/`, `deployment/grafana/` |
| Работать с Kafka | `src/streaming/`; схемы в `schemas/`; registry в compose-профиле `schema` |
| Развернуть проект | `deployment/docker-compose.yml`, `Dockerfile.api`, `Dockerfile.etl` |
| Изучить данные | `notebooks/01_data_preparation.ipynb` |
| Написать статью/отчёт | `docs/report.md`, `artifacts/*.json`, `docs/model_card.md` |
| Подготовить защиту | `docs/defense_script.md`, `docs/presentation.md`, `docs/compliance_checklist.md` |

---

## 9. Что важно знать перед работой

1. **Два разных «диагноза» в ответе:** `predicted_class` — argmax для отображения, `triage_class` — результат порогового правила для recall и urgent. Не перепутайте при доработке.
2. **Порядок классов фиксирован** в `CLASS_ORDER`; он используется в данных, SQL, модели и API.
3. **Целостность модели:** `model.sha256` проверяется при загрузке. После изменения `model.joblib` обновите sidecar.
4. **Тестовая выборка уже использовалась** для финальной оценки и A/B; для новых решений лучше новая отложенная выборка.
5. **Сырые данные не коммитятся**; положите Excel в `data/raw`.
6. **Публичная версия датасета обрезана по диапазонам** (CRP ≤ 30, ESR ≤ 49), поэтому экстраполяция не валидирована.
7. **В venv нет pip** (создан через uv): используйте `uv pip ... --python .venv\Scripts\python.exe`.
8. **Playwright и Chromium установлены**; для e2e нужен живой API и `RUN_E2E=1`.
9. **Docker обязателен** для Postgres/Redis/Kafka; без него интеграционные тесты пропускаются.
10. **Один центр, Багдад** — внешняя валидация всё ещё не проведена.
