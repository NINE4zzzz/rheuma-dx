<div align="center">

<h1>🩺 rheuma-dx</h1>

<p>
  <b>Система поддержки врачебных решений для дифференциальной диагностики<br/>
  ревматических и аутоиммунных заболеваний по лабораторной панели</b>
</p>

<p>
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white"/>
  <img alt="Model" src="https://img.shields.io/badge/Модель-v1.2.0-8A2BE2?style=for-the-badge"/>
  <img alt="XGBoost" src="https://img.shields.io/badge/XGBoost-финальная_модель-EB5E28?style=for-the-badge"/>
  <img alt="FastAPI" src="https://img.shields.io/badge/FastAPI-REST_API-009688?style=for-the-badge&logo=fastapi&logoColor=white"/>
</p>

<p>
  <img alt="Docker" src="https://img.shields.io/badge/Docker-Compose-2496ED?style=flat-square&logo=docker&logoColor=white"/>
  <img alt="PostgreSQL" src="https://img.shields.io/badge/PostgreSQL-16-4169E1?style=flat-square&logo=postgresql&logoColor=white"/>
  <img alt="Redis" src="https://img.shields.io/badge/Redis-7-DC382D?style=flat-square&logo=redis&logoColor=white"/>
  <img alt="Kafka" src="https://img.shields.io/badge/Kafka-3.9_KRaft-231F20?style=flat-square&logo=apachekafka&logoColor=white"/>
  <img alt="Prometheus" src="https://img.shields.io/badge/Prometheus-monitoring-E6522C?style=flat-square&logo=prometheus&logoColor=white"/>
  <img alt="Grafana" src="https://img.shields.io/badge/Grafana-dashboards-F46800?style=flat-square&logo=grafana&logoColor=white"/>
  <img alt="License" src="https://img.shields.io/badge/Лицензия-TBD-lightgrey?style=flat-square"/>
  <img alt="CI" src="https://img.shields.io/badge/CI-TBD-lightgrey?style=flat-square"/>
</p>

<p>
  <a href="#-что-это">Обзор</a> &nbsp;•&nbsp;
  <a href="#-возможности">Возможности</a> &nbsp;•&nbsp;
  <a href="#-архитектура">Архитектура</a> &nbsp;•&nbsp;
  <a href="#-технологический-стек">Стек</a> &nbsp;•&nbsp;
  <a href="#-быстрый-старт">Быстрый старт</a> &nbsp;•&nbsp;
  <a href="#-тестирование">Тесты</a> &nbsp;•&nbsp;
  <a href="#-документация-и-артефакты">Документация</a>
</p>

</div>

---

## 🔎 Что это

**rheuma-dx** — прототип CDSS (*Clinical Decision Support System*, система поддержки принятия врачебных решений). Он помогает ориентироваться в дифференциальной диагностике ревматических и аутоиммунных заболеваний: по стандартной лабораторной панели система предлагает наиболее вероятные диагнозы и **объясняет**, почему.

<div align="center">

| 📊 **12 085** | 🧬 **14** | 🏷️ **7** | 🎯 **top-3** |
|:---:|:---:|:---:|:---:|
| записей в датасете | лабораторных признаков | классов диагнозов | диагноза на выходе |

</div>

### Что на входе и что на выходе

<table>
<tr>
<td width="40%" valign="top">

#### 📥 Вход
- **14** лабораторных показателей
- возраст
- пол

</td>
<td width="60%" valign="top">

#### 📤 Выход
- 🎯 **top-3 диагноза** с вероятностями
- 🔍 **SHAP-объяснение** — какие показатели повлияли на результат
- 📐 **conformal-набор** — набор диагнозов со статистической гарантией покрытия
- 🚨 **флаг срочности**
- 🤷 **зона abstain** — случаи, когда модель честно воздерживается от ответа

</td>
</tr>
</table>

Проект — это не только модель, а законченная система: **веб-интерфейс (RU/EN)**, **REST API**, **feature store**, **потоковая обработка на Kafka** и **мониторинг дрейфа данных**.

> [!WARNING]
> **Исследовательский прототип.** Это не медицинское изделие. Использовать его в клинической практике без внешней валидации нельзя — см. [Ограничения и планы](#-ограничения-и-планы).

### 👥 С чего начать

| Если вы… | Читайте |
|---|---|
| 👀 быстро смотрите репозиторий (рекрутер, тимлид) | [Возможности](#-возможности) → [Архитектура](#-архитектура) → [Стек](#-технологический-стек) |
| 💻 хотите запустить проект | [Быстрый старт](#-быстрый-старт) → [Переменные окружения](#-переменные-окружения) → [Тестирование](#-тестирование) |
| 🧪 изучаете модель и данные (ML-инженер, исследователь) | [Как читать результат](#-как-читать-результат) → [Важно знать](#-важно-знать-о-модели-и-данных) → [Документация и артефакты](#-документация-и-артефакты) |

---

## ✨ Возможности

<table>
<tr>
<td align="center" width="33%" valign="top">
<h3>🎯</h3>
<b>Top-3 предсказание</b><br/>
Три наиболее вероятных диагноза с вероятностями
</td>
<td align="center" width="33%" valign="top">
<h3>🔍</h3>
<b>SHAP-объяснения</b><br/>
Глобальные (по модели) и локальные (по пациенту) объяснения
</td>
<td align="center" width="33%" valign="top">
<h3>📐</h3>
<b>Conformal-набор</b><br/>
Не один «угаданный» ответ, а набор классов с гарантией покрытия
</td>
</tr>
<tr>
<td align="center" valign="top">
<h3>🚨</h3>
<b>Триаж и срочность</b><br/>
Пороговое правило, настроенное на высокий recall срочных случаев
</td>
<td align="center" valign="top">
<h3>🤷</h3>
<b>Зона abstain</b><br/>
При низкой уверенности система не навязывает диагноз
</td>
<td align="center" valign="top">
<h3>🌍</h3>
<b>Интерфейс RU / EN</b><br/>
Лёгкий UI на HTML, CSS и vanilla JavaScript
</td>
</tr>
<tr>
<td align="center" valign="top">
<h3>🔌</h3>
<b>REST API</b><br/>
FastAPI, валидация через Pydantic v2, метрики для Prometheus
</td>
<td align="center" valign="top">
<h3>📡</h3>
<b>Kafka-стриминг</b><br/>
Producer → consumer → предсказания; сбойные события уходят в DLQ
</td>
<td align="center" valign="top">
<h3>🗄️</h3>
<b>Feature store</b><br/>
Офлайн — PostgreSQL, онлайн — Redis
</td>
</tr>
<tr>
<td align="center" valign="top">
<h3>📊</h3>
<b>Мониторинг дрейфа</b><br/>
PSI / KS, лаг Kafka, дашборды в Grafana
</td>
<td align="center" valign="top">
<h3>🧪</h3>
<b>A/B и shadow-тесты</b><br/>
Сравнение моделей и последовательный анализ
</td>
<td align="center" valign="top">
<h3>🧾</h3>
<b>Готовые документы</b><br/>
Model card, PDF-отчёт, презентация PPTX, чек-лист соответствия
</td>
</tr>
</table>

---

## 🧭 Как читать результат

В ответе системы присутствуют **два разных «диагноза»**. Это сделано намеренно:

| Поле | Что это | Зачем нужно |
|---|---|---|
| `predicted_class` | Класс с максимальной вероятностью (argmax) | **Показать** основное предсказание |
| `triage_class` | Результат **порогового правила** | **Не пропустить** срочные случаи (высокий recall, urgent) |

> [!IMPORTANT]
> Эти два значения могут не совпадать. При доработке модели, API или UI не смешивайте их.

<details>
<summary><b>📖 Мини-глоссарий терминов</b></summary>

<br/>

| Термин | Простыми словами |
|---|---|
| **CDSS** | Система, которая помогает врачу принять решение, но не заменяет его |
| **Дифференциальная диагностика** | Сравнение похожих заболеваний, чтобы выбрать наиболее вероятное |
| **SHAP** | Метод объяснения: показывает вклад каждого признака в ответ модели |
| **Conformal prediction** | Метод, который выдаёт набор классов, содержащий верный ответ с заданной вероятностью |
| **Abstain** | Решение модели «не отвечать», если уверенность недостаточна |
| **Триаж (triage)** | Сортировка случаев по срочности |
| **Recall** | Доля реальных положительных случаев, которые модель нашла |
| **Feature store** | Хранилище признаков, общее для обучения и работы системы |
| **PSI / KS** | Статистические показатели дрейфа: насколько новые данные отличаются от обучающих |
| **DLQ (dead-letter queue)** | Отдельный топик для событий, которые не удалось обработать |
| **KRaft** | Режим Kafka без отдельного ZooKeeper |

</details>

---

## 🏗️ Архитектура

### Общая схема

```mermaid
flowchart LR
    XLS["📄 Excel"] --> RAW["raw.patients"]
    RAW --> CLN["cleaned.patients"]
    CLN --> FEAT["features.patient_features"]

    subgraph STORE["🗄️ Хранение признаков"]
        FS["fs.patient_features<br/>(PostgreSQL)"]
        RDS[("Redis<br/>online store")]
    end
    FEAT --> FS --> RDS

    subgraph ML["🧠 Обучение"]
        TRAIN["LogReg · RF · LightGBM<br/>XGBoost · SVM · MLP"]
        MODEL["artifacts/model.joblib"]
        TRAIN --> MODEL
    end
    FEAT --> TRAIN

    subgraph SERVE["⚡ Serving"]
        API["FastAPI"]
        UI["🖥️ Веб-интерфейс RU/EN"]
        API --> UI
    end
    MODEL --> API

    subgraph STREAM["📡 Streaming"]
        PROD["Kafka producer"]
        RAWT{{"lab.results.raw"}}
        CONS["Consumer"]
        PRED["predictions"]
        DLQ{{"DLQ"}}
        PROD --> RAWT --> CONS
        CONS --> PRED
        CONS --> DLQ
    end
    FEAT --> PROD
    CONS --> FS
    CONS --> RDS

    subgraph OBS["📊 Мониторинг"]
        PROM["Prometheus"] --> GRAF["Grafana"]
    end
    CONS --> PROM
    API -.-> PROM
```

<details>
<summary><b>🔤 Та же схема в ASCII</b></summary>

```text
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

</details>

### Этапы по шагам

| № | Этап | Что происходит |
|:-:|---|---|
| 1 | **Загрузка** | Исходный Excel читается и попадает в PostgreSQL (`raw.patients`) |
| 2 | **Очистка** | Данные нормализуются и проверяются (`cleaned.patients`) |
| 3 | **Признаки** | Формируется таблица признаков (`features.patient_features`) |
| 4 | **Feature store** | Признаки сохраняются офлайн (PostgreSQL, `fs.patient_features`) и онлайн (Redis) |
| 5 | **Обучение** | Сравниваются LogReg, RF, LightGBM, XGBoost, SVM и MLP; финальная модель сохраняется в `artifacts/model.joblib` |
| 6 | **Serving** | FastAPI загружает модель (с проверкой целостности) и отдаёт предсказания через REST API и UI |
| 7 | **Стриминг** | Producer публикует результаты анализов в `lab.results.raw`; consumer считает предсказания и пишет их в БД, feature store и Redis; некорректные события уходят в DLQ |
| 8 | **Мониторинг** | Prometheus собирает метрики, Grafana их визуализирует |

> [!NOTE]
> Слои в PostgreSQL: `raw` → `cleaned` → `features` → `enriched` → `predictions` (см. `sql/layers.sql`). Офлайн-хранилище признаков описано в `sql/feature_store.sql`.

---

## 🧰 Технологический стек

| Слой | Инструменты |
|---|---|
| 🐍 **Язык и окружение** | Python 3.11, `uv`, venv, `requirements*.txt`, `pyproject.toml` |
| 📊 **Данные и EDA** | pandas, numpy, openpyxl, scipy, matplotlib, Jupyter Notebook |
| 🧠 **ML** | scikit-learn, XGBoost, LightGBM, Optuna, SHAP, joblib |
| 🗄️ **Хранение** | PostgreSQL, Redis, SQLAlchemy, psycopg2 |
| 📡 **Потоковая обработка** | Apache Kafka (KRaft), kafka-python, Confluent Schema Registry |
| ⚡ **Serving** | FastAPI, Pydantic v2, Uvicorn, Prometheus Client |
| 🖥️ **UI** | HTML, CSS, vanilla JavaScript |
| 📈 **Мониторинг** | Prometheus, Grafana, PSI/KS drift |
| 🐳 **Контейнеризация** | Docker, Docker Compose |
| 🧪 **Тесты** | pytest, pytest-cov, coverage.py, Playwright (e2e), httpx |
| 📝 **Документация** | Markdown, ReportLab (PDF), python-pptx (PPTX) |
| 🔀 **Версионирование** | Git, GitHub (remote пока не настроен) |

<details>
<summary><b>📦 Версии зависимостей и роли пакетов</b> (из <code>requirements-lock.txt</code>, создан через <code>uv pip compile requirements.txt</code>)</summary>

<br/>

| Пакет | Версия | Роль |
|---|---:|---|
| `pandas` | 3.1.2 | Таблицы, ETL, feature engineering, анализ |
| `numpy` | 2.4.6 | Числовые массивы, вероятности, bootstrap |
| `scipy` | 1.17.1 | Wilcoxon, McNemar, KS-тест, распределения |
| `openpyxl` | 3.1.5 | Чтение исходного Excel |
| `lxml` | 6.2.1 | Разбор HTML при web-scraping |
| `scikit-learn` | 1.9.1 | Baseline LogReg, RF/SVM/MLP, Pipeline, метрики, CV, isotonic-калибровка |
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
| `pydantic` | 2.14.4 | Валидация запросов и ответов |
| `httpx` | 0.29.0 | TestClient, клиент Schema Registry, нагрузочный тест |
| `prometheus-client` | 0.26.0 | Метрики API |
| `matplotlib` | 3.11.2 | Графики, архитектурная схема, SHAP, калибровка |
| `python-pptx` | 1.0.2 | Презентация PPTX |
| `reportlab` | 5.1.3 | PDF-отчёт |
| `joblib` | 1.6.0 | Сериализация модели |
| `python-dotenv` | 1.2.4 | Загрузка `.env` |

**Dev-зависимости:** `pytest`, `pytest-cov`, `playwright` 1.65.3 (+ Chromium).

**Docker-образы:** `postgres:16-alpine`, `redis:7-alpine`, `apache/kafka:3.9.0`, `confluentinc/cp-schema-registry:7.7.1`, `prom/prometheus:v2.55.1`, `grafana/grafana:11.3.0`.

</details>

---

## 🚀 Быстрый старт

Все команды выполняются **из корня проекта** в **PowerShell**.

**Что понадобится заранее:**

- Python 3.11 и [`uv`](https://docs.astral.sh/uv/)
- Docker и Docker Compose
- исходный Excel-файл с данными (в репозитории он **не хранится**)

| Шаг | Что делаем | Результат |
|:-:|---|---|
| 1️⃣ | [Окружение](#1️⃣-окружение) | Готовое виртуальное окружение и `.env` |
| 2️⃣ | [Инфраструктура](#2️⃣-инфраструктура-docker) | Запущены PostgreSQL, Redis, Kafka |
| 3️⃣ | [Данные и ETL](#3️⃣-данные-и-etl) | Заполненные БД, feature store и выборки |
| 4️⃣ | [Обучение](#4️⃣-обучение-модели) | Модель в `artifacts/` |
| 5️⃣ | [API и UI](#5️⃣-api-и-веб-интерфейс) | Работающий сервис на порту `8000` |
| 6️⃣ | [Тесты](#6️⃣-тесты) | Проверка, что всё работает |

### 1️⃣ Окружение

Создаём виртуальное окружение через `uv`, устанавливаем зависимости (рабочие и для разработки) и копируем шаблон настроек.

```powershell
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

> [!TIP]
> В окружении, созданном через `uv`, **нет `pip`**. Устанавливайте пакеты так: `uv pip install --python .venv\Scripts\python.exe <пакет>`.

### 2️⃣ Инфраструктура (Docker)

Поднимаем PostgreSQL, Redis и Kafka. Schema Registry и мониторинг включаются отдельно — через compose-профили.

```powershell
# обязательное: база данных, кэш, брокер сообщений
docker compose -f deployment/docker-compose.yml up -d postgres redis kafka kafka-init

# опционально: Schema Registry
docker compose -f deployment/docker-compose.yml --profile schema up -d schema-registry

# опционально: мониторинг (Prometheus + Grafana)
docker compose -f deployment/docker-compose.yml --profile monitoring up -d prometheus grafana
```

### 3️⃣ Данные и ETL

Сначала положите исходный Excel в `data/raw/`. Команды ниже загрузят данные, построят слои в PostgreSQL, заполнят feature store и подготовят обучающие выборки.

```powershell
$env:PYTHONPATH='.'
.venv\Scripts\python.exe -m src.data.load_raw          # загрузка исходного Excel
.venv\Scripts\python.exe -m src.etl_pipeline --init    # инициализация ETL и слоёв БД
.venv\Scripts\python.exe -m src.features.materialize   # материализация feature store
.venv\Scripts\python.exe -m src.data.make_dataset      # train/val/test в data/processed
```

### 4️⃣ Обучение модели

Последовательность: baseline → эксперименты → финальная модель → улучшения → постобработка.

```powershell
.venv\Scripts\python.exe -m src.models.train_baseline          # базовая модель
.venv\Scripts\python.exe -m src.models.train_experiments       # сравнение алгоритмов (Optuna + CV)
.venv\Scripts\python.exe -m src.models.train_final             # финальная модель
.venv\Scripts\python.exe -m src.models.improve_final           # улучшения
.venv\Scripts\python.exe -m src.models.postprocessing --apply  # постобработка
```

> [!NOTE]
> Полный цикл обучения выполняется долго. Результат сохраняется в `artifacts/`, включая `model.joblib`.

### 5️⃣ API и веб-интерфейс

Запустите API в Docker или локально через Uvicorn (порт `8000`). Исходники UI лежат в `src/api/static/`.

```powershell
# вариант 1: в Docker
docker compose -f deployment/docker-compose.yml up -d --build api

# вариант 2: локально
.venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8000
```

### 6️⃣ Тесты

```powershell
$env:RUN_INTEGRATION='1'; $env:RUN_E2E='1'
.venv\Scripts\python.exe -m pytest --cov=src
```

Подробности — в разделе [Тестирование](#-тестирование).

<details>
<summary><b>🛠️ Дополнительные команды: аналитика, мониторинг, упаковка</b></summary>

```powershell
# Аналитика и эксперименты
.venv\Scripts\python.exe -m src.models.ab_test                      # A/B-сравнение моделей
.venv\Scripts\python.exe -m src.ab.shadow --simulate                # симуляция shadow A/B
.venv\Scripts\python.exe -m src.models.rare_experiment --trials 20  # эксперимент с редкими классами

# Мониторинг и БД
.venv\Scripts\python.exe -m src.monitoring.drift                    # дрейф данных (PSI/KS)
.venv\Scripts\python.exe -m src.monitoring.kafka_lag                # лаг consumer'а Kafka
.venv\Scripts\python.exe -m src.db.migrate --status                 # статус миграций
.venv\Scripts\python.exe scripts\load_test.py --requests 50 --concurrency 5   # нагрузочный тест

# Упаковка и документы
.venv\Scripts\python.exe scripts\build_manifest.py                  # манифест артефактов
.venv\Scripts\python.exe scripts\package_release.py                 # сборка релиза
.venv\Scripts\python.exe scripts\build_report.py                    # PDF-отчёт
.venv\Scripts\python.exe scripts\build_slides.py                    # презентация PPTX
```

</details>

---

## 📁 Структура проекта

```text
Проект по умолчанию/
├── README.md                    # обзор, метрики, быстрый старт
├── pyproject.toml               # пакет, настройки pytest/ruff/black/coverage
├── requirements.txt             # runtime-зависимости
├── requirements-dev.txt         # pytest, coverage, playwright
├── requirements-lock.txt        # зафиксированные версии
├── .env.example                 # шаблон переменных окружения
├── .gitignore / .gitattributes
│
├── data/
│   ├── raw/                     # исходный Excel (не коммитится)
│   ├── processed/               # train/val/test, prepared (генерируется)
│   ├── samples/                 # пример запроса к API
│   └── reference/               # справочник антител + scraped enrichment
│
├── sql/
│   ├── schema.sql               # схемы
│   ├── layers.sql               # raw/cleaned/features/enriched/predictions
│   ├── feature_store.sql        # офлайн-хранилище и SQL-функции
│   ├── queries.sql              # аналитические запросы
│   └── migrations/              # версионируемые миграции
│
├── notebooks/                   # 01_data_preparation … 04_final_model
│
├── src/
│   ├── data/                    # load_raw, preprocessing, make_dataset, scraping, contracts
│   ├── models/                  # baseline, experiments, final, improve, predict, ab_test, conformal…
│   ├── features/                # feature_store, materialize
│   ├── api/                     # main, schemas, deps, metrics, static/ (UI)
│   ├── streaming/               # producer, consumer, topics, schemas, schema_registry
│   ├── monitoring/              # drift, kafka_lag
│   ├── ab/                      # shadow A/B, последовательный анализ
│   ├── db/                      # запуск миграций
│   ├── utils/                   # io, logging, seeds, artifacts
│   └── etl_pipeline.py          # ETL-пайплайн
│
├── tests/
│   ├── unit/                    # быстрые unit-тесты
│   ├── integration/             # API, Postgres/Redis, Kafka, миграции
│   └── e2e/                     # Playwright-тесты UI
│
├── deployment/
│   ├── Dockerfile.api           # образ API
│   ├── Dockerfile.etl           # образ ETL
│   ├── docker-compose.yml       # вся инфраструктура
│   ├── prometheus/              # prometheus.yml + alerts.yml
│   └── grafana/                 # provisioning + JSON дашбордов
│
├── schemas/                     # JSON Schema событий
├── scripts/                     # build_report, build_slides, load_test, manifest, release
├── artifacts/                   # model.joblib, метрики, аудиты, манифест
└── docs/                        # требования, архитектура, model card, отчёты
```

---

## ⚙️ Переменные окружения

Скопируйте `.env.example` в `.env` и при необходимости измените значения. Полный список — в `.env.example`.

<details open>
<summary><b>🔑 Ключевые переменные</b></summary>

<br/>

| Переменная | Назначение | По умолчанию |
|---|---|---|
| `DATABASE_URL` | Подключение к PostgreSQL | `postgresql+psycopg2://rheuma:rheuma@localhost:5433/rheuma` |
| `REDIS_URL` | Подключение к Redis | `redis://localhost:6379/0` |
| `KAFKA_BOOTSTRAP_SERVERS` | Адреса брокеров Kafka | `localhost:9092` |
| `KAFKA_TOPIC_RAW` | Топик исходных событий | `lab.results.raw` |
| `KAFKA_TOPIC_FEATURES` | Топик признаков | `lab.results.features` |
| `KAFKA_TOPIC_PREDICTIONS` | Топик предсказаний | `predictions` |
| `KAFKA_TOPIC_DLQ` | Dead-letter топик | `lab.results.dlq` |
| `KAFKA_CONSUMER_GROUP` | Consumer group | `rheuma-consumer` |
| `SCHEMA_REGISTRY_URL` | Адрес Schema Registry | не задан (используются локальные схемы) |
| `MODEL_PATH` | Путь к файлу модели | `artifacts/model.joblib` |
| `RAW_DATA_PATH` | Путь к исходному Excel | `data/raw/...xlsx` |
| `RANDOM_SEED` | Seed для воспроизводимости | `42` |
| `OPTUNA_TRIALS` | Число trials в Optuna | `10` |
| `N_CV_FOLDS` | Число фолдов кросс-валидации | `5` |
| `LOG_LEVEL` | Уровень логирования | `INFO` |

</details>

---

## 🧠 Важно знать о модели и данных

> [!IMPORTANT]
> Прочитайте этот блок **до** внесения изменений в модель, данные или API.

| № | О чём речь | Что нужно знать |
|:-:|---|---|
| 1 | **Два разных «диагноза»** | `predicted_class` — argmax для отображения, `triage_class` — результат порогового правила для recall и urgent. Не путайте при доработке |
| 2 | **Порядок классов зафиксирован** | Он задан в `CLASS_ORDER` и используется в данных, SQL, модели и API |
| 3 | **Целостность модели** | `model.sha256` проверяется при загрузке. После любого изменения `model.joblib` обновите этот sidecar-файл |
| 4 | **Тестовая выборка уже использована** | Она применялась для финальной оценки и A/B. Для новых решений лучше завести новую отложенную выборку |
| 5 | **Сырые данные не коммитятся** | Положите Excel-файл в `data/raw/` самостоятельно |
| 6 | **Датасет обрезан по диапазонам** | В публичной версии CRP ≤ 30 и ESR ≤ 49, поэтому экстраполяция за эти пределы не валидирована |
| 7 | **Один центр — Багдад** | Внешняя валидация пока не проведена |

<details>
<summary><b>🔧 Практические замечания по окружению</b></summary>

<br/>

- В venv нет `pip` (окружение создано через `uv`): используйте `uv pip ... --python .venv\Scripts\python.exe`.
- Playwright и Chromium входят в dev-зависимости; для e2e-тестов нужен **запущенный API** и `RUN_E2E=1`.
- **Docker обязателен** для PostgreSQL, Redis и Kafka; без него интеграционные тесты пропускаются.

</details>

---

## 🧪 Тестирование

| Уровень | Где лежит | Как запустить |
|---|---|---|
| ⚡ **Unit** | `tests/unit/` | `pytest` — запускаются по умолчанию, быстрые |
| 🔗 **Интеграционные** | `tests/integration/` | `RUN_INTEGRATION=1`; нужен Docker (Postgres, Redis, Kafka), иначе тесты пропускаются |
| 🖥️ **E2E (UI)** | `tests/e2e/` | `RUN_E2E=1`; нужны запущенный API и Playwright + Chromium |

```powershell
# Только unit-тесты
.venv\Scripts\python.exe -m pytest

# Все тесты с отчётом о покрытии
$env:RUN_INTEGRATION='1'; $env:RUN_E2E='1'
.venv\Scripts\python.exe -m pytest --cov=src
```

Интеграционные тесты API находятся в `tests/integration/test_api.py`.

---

## 📚 Документация и артефакты

| Путь | Что там искать |
|---|---|
| 📖 `docs/` | Требования, архитектура, `model_card.md`, `experiments.md`, `report.md`, `defense_script.md`, `presentation.md`, `compliance_checklist.md` |
| 📦 `artifacts/` | `model.joblib` (и `model.sha256`), метрики в JSON, аудиты, манифест, `error_examples.csv`, `shap/` |
| 📓 `notebooks/` | Ноутбуки `01_data_preparation` … `04_final_model` — исследование данных и разработка модели |
| 🛠️ `scripts/` | Сборка отчёта и презентации, нагрузочный тест, манифест, упаковка релиза |
| 🗄️ `sql/` | Схемы, слои данных, feature store, аналитические запросы, миграции |
| 📨 `schemas/` | JSON Schema событий для Kafka |
| 🐳 `deployment/` | Dockerfile'ы, `docker-compose.yml`, конфигурация Prometheus и Grafana |

<details>
<summary><b>🧭 Как использовать проект под свои цели</b></summary>

<br/>

| Цель | Что использовать |
|---|---|
| Переобучить / улучшить модель | `src/models/train_final.py`, `improve_final.py`, `postprocessing.py`; данные в `data/processed` |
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
| Написать статью / отчёт | `docs/report.md`, `artifacts/*.json`, `docs/model_card.md` |
| Подготовить защиту | `docs/defense_script.md`, `docs/presentation.md`, `docs/compliance_checklist.md` |

</details>

---

## 🗺️ Ограничения и планы

**Известные ограничения**

- ❌ **Внешняя валидация не проведена** — все данные получены из одного центра (Багдад).
- ❌ **Экстраполяция не валидирована** — публичный датасет обрезан по диапазонам (CRP ≤ 30, ESR ≤ 49).
- ⚠️ **Тестовая выборка уже использовалась** для финальной оценки и A/B — для новых решений нужна свежая отложенная выборка.
- ⚠️ **Git remote ещё не настроен** — статус CI и публикация релизов пока не определены (TBD).

**Планы развития**

<!-- TODO: добавить запланированные этапы -->
- 🧠 **Логика приоритизации:** - сначала доверие к модели (валидация и данные), затем MLOps-зрелость, и только потом клинический пилот и регуляторика. Каждый этап заканчивается измеримым критерием.
- 🔍 **Расширение** - Добавление нескольких баз данных и обучение модели на основе новых данных.
- 👥 **Живое тестирование** - взаимодействие с настоящим ревматологом для внесения правок и корректировок в проект
- ⚙️ **Модернизация** - повышенная калибровка, качество модели, политики безопасности, сертификация, автоалерты дрейфа 
---

## 📄 Лицензия и контакты

| | |
|---|---|
| **Автор / контакты** | Любящий муж Юли - Задорин Артём, sematemacorporation@gmail.com, @NINE4zzzz |

<div align="center">

<sub>rheuma-dx · модель v1.2.0 · Python 3.11 · исследовательский прототип</sub>

</div>
