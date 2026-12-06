# rheuma-dx

**Дифференциальная диагностика ревматических и аутоиммунных заболеваний по лабораторной панели.**

Итоговый проект аттестации «Инженер-архитектор в сфере ИИ» (вариант «Здравоохранение»). Система поддержки принятия решений для ревматолога: по 14 лабораторным показателям и демографии возвращает **top-3 диагноза с вероятностями**, **SHAP-объяснение** и **флаг срочности**. Модель не заменяет врача.

---

## Ключевые результаты

Все числа получены запуском кода на реальном датасете (`artifacts/metrics.json`).

| Метрика (test, n = 1 813) | Значение | Цель |
|---|---|---|
| Macro-recall | **0.844** | ≥ 0.80 ✅ |
| Macro-F1 | 0.838 | — |
| Macro-FPR (OvR) | **0.027** | < 0.20 ✅ |
| Control FPR | 0.011 | < 0.20 ✅ |
| ROC-AUC OvR | 0.988 | — |
| PR-AUC | 0.941 | — |
| Top-3 recall (macro) | **0.9997** | — |
| Conformal-покрытие (α=0.10) | 0.896 | ≈0.90 ✅ |
| p95 инференса (с SHAP) | **10.1 мс** | < 300 мс ✅ |
| Recall худшего класса (АС) | 0.696 | ≥ 0.75 ❌ |
| Max equalized-odds diff | 0.111 (пол), 0.120 (возраст) | ≤ 0.10 ❌ |

Сравнение с baseline (LogisticRegression): test macro-F1 0.791 → 0.853 (argmax) / 0.838 (пороговое правило), macro-recall 0.824 → 0.844, macro-FPR 0.034 → 0.027. Версия 1.1.0 добавляет conformal-наборы, bootstrap-CI, top-3-оценку и equalized-odds постобработку для пола (max EO 0.178 → 0.111).

## Датасет

Mahdi M. F., Jahani A., Abd D. H. *Diagnosis of Rheumatic and Autoimmune Diseases Dataset*. **Data in Brief 60:111623 (2025)**, PMCID [PMC12152559](https://pmc.ncbi.nlm.nih.gov/articles/PMC12152559/), DOI [10.1016/j.dib.2025.111623](https://doi.org/10.1016/j.dib.2025.111623). Harvard Dataverse DOI 10.7910/DVN/VM4OR3, лицензия **CC0 1.0**.

12 085 записей · 14 признаков · 7 классов (РА, АС, Шёгрен, ПсА, СКВ, РеА, Control) · дисбаланс 5.52:1 · пропуски 9–43% · один госпиталь и 3 лаборатории Багдада (2019–2024).

> Исходный `.xlsx` не коммитится (`.gitignore`). Положите его в `data/raw/Rheumatic and Autoimmune Disease Dataset.xlsx`.

## Архитектура

![Архитектура](docs/architecture.png)

Подробно: [docs/architecture.md](docs/architecture.md).

## Структура репозитория

```
rheuma-dx/
├── README.md, Makefile, make.ps1, pyproject.toml, requirements*.txt
├── .env.example, .gitignore, .dockerignore
├── data/           # raw (не коммитится), processed, samples, reference
├── sql/            # schema.sql, layers.sql, queries.sql, feature_store.sql
├── notebooks/      # 01_data_preparation ... 04_final_model (исполнены)
├── src/
│   ├── data/       # load_raw, preprocessing, make_dataset, scrape_enrichment
│   ├── models/     # baseline, experiments, final, predict, thresholding, hypotheses, evaluation
│   ├── features/   # feature_store (offline Postgres + online Redis), materialize
│   ├── api/        # FastAPI: main, schemas, deps, metrics
│   ├── streaming/  # Kafka producer/consumer/topics
│   ├── utils/      # seeds, logging, io
│   └── etl_pipeline.py
├── tests/          # unit + integration (TestClient, реальные Postgres/Redis)
├── deployment/     # Dockerfile.api, Dockerfile.etl, docker-compose.yml, prometheus/
├── docs/           # requirements, architecture, experiments, model_card, ab_test_plan,
│                   # assumptions, data_dictionary, defense_script, report.pdf, presentation.*
└── artifacts/      # model.joblib + sha256, metrics.json, shap/, figures/, coverage/
```

## Быстрый старт

Требования: Python 3.11, Docker Desktop (или Docker Engine + Compose), 8 ГБ RAM.

### 1. Окружение

```powershell
# Windows PowerShell (uv установлен)
uv venv --python 3.11 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements.txt -r requirements-dev.txt
Copy-Item .env.example .env
```

```bash
# Linux / macOS
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env
```

> `make` доступен на Unix; на Windows без make используйте `.\make.ps1 <target>` или команды ниже.

### 2. Инфраструктура (Postgres, Redis, Kafka)

```powershell
docker compose -f deployment/docker-compose.yml up -d postgres redis kafka kafka-init
```

> На этой машине порт 5432 занят нативным PostgreSQL 18, поэтому контейнер проброшен на **5433** (см. `.env.example`).

### 3. Данные и ETL

```powershell
$env:PYTHONPATH='.'
.venv\Scripts\python.exe -m src.data.load_raw          # Excel -> raw.patients
.venv\Scripts\python.exe -m src.etl_pipeline --init    # raw -> cleaned -> features -> enriched -> fs
.venv\Scripts\python.exe -m src.features.materialize   # offline -> Redis
```

### 4. Подготовка сплитов и обучение

```powershell
.venv\Scripts\python.exe -m src.data.make_dataset
.venv\Scripts\python.exe -m src.models.train_baseline
.venv\Scripts\python.exe -m src.models.train_experiments   # ~15 мин, Optuna
.venv\Scripts\python.exe -m src.models.train_final
.venv\Scripts\python.exe -m src.models.hypotheses
```

### 5. API

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.main:app --port 8000
```

Swagger: <http://127.0.0.1:8000/docs> · метрики: <http://127.0.0.1:8000/metrics> · health: <http://127.0.0.1:8000/health>

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary "@data/samples/patient_example.json"
```

```json
{
  "predicted_class": "rheumatoid_arthritis",
  "predicted_disease": "Rheumatoid Arthritis",
  "probability": 0.7654,
  "triage_class": "rheumatoid_arthritis",
  "top3": [
    {"class_id": "rheumatoid_arthritis", "disease": "Rheumatoid Arthritis", "probability": 0.7654},
    {"class_id": "ankylosing_spondylitis", "disease": "Ankylosing Spondylitis", "probability": 0.2319},
    {"class_id": "psoriatic_arthritis", "disease": "Psoriatic Arthritis", "probability": 0.0012}
  ],
  "urgent": true,
  "urgent_reason": "high model confidence 0.77 for Rheumatoid Arthritis",
  "shap_top_features": [
    {"feature": "rf", "value": 34.2, "shap_value": 0.647, "direction": "increases"},
    {"feature": "anti_ccp", "value": 29.9, "shap_value": 0.4933, "direction": "increases"},
    {"feature": "esr", "value": 39.0, "shap_value": 0.2333, "direction": "increases"},
    {"feature": "hla_b27", "value": 1.0, "shap_value": -0.2275, "direction": "decreases"},
    {"feature": "rf_ccp_ratio", "value": 1.107, "shap_value": 0.122, "direction": "increases"}
  ],
  "model_version": "1.0.0",
  "latency_ms": 22.03,
  "request_id": "ecd4b3be-a180-4edb-9f8e-4f2bf0ecbce4"
}
```

### 6. Тесты

```powershell
.venv\Scripts\python.exe -m pytest --cov=src --cov-report=html:artifacts/coverage
```

Покрытие: **75%** (порог 60%), 107 тестов. Интеграционные тесты с реальными Postgres/Redis:

```powershell
$env:RUN_INTEGRATION='1'; .venv\Scripts\python.exe -m pytest tests/integration/test_feature_store_db.py
```

### 7. Streaming

```powershell
.venv\Scripts\python.exe -m src.streaming.producer --limit 50
.venv\Scripts\python.exe -m src.streaming.consumer --max-messages 50
```

Проверено: 50 событий → 50 уникальных `event_id` в `predictions.patient_predictions`, lag consumer group = 0, значения записаны в Redis. Или через compose: `docker compose -f deployment/docker-compose.yml --profile streaming up --build producer consumer`.

### 8. Отчёт и презентация

```powershell
.venv\Scripts\python.exe scripts/build_report.py     # docs/report.pdf (9 стр.)
.venv\Scripts\python.exe scripts/build_slides.py     # docs/presentation.pptx / .pdf (15 слайдов)
```

## Docker Compose

Файл: `deployment/docker-compose.yml`.

| Сервис | Назначение | Профиль |
|---|---|---|
| `postgres` | слои данных, feature store, предсказания | default |
| `redis` | online feature store | default |
| `kafka`, `kafka-init` | KRaft-брокер и создание топиков | default |
| `api` | FastAPI | default |
| `etl` | прогон ETL | `etl` |
| `producer`, `consumer` | потоковая обработка | `streaming` |
| `prometheus` | сбор метрик | `monitoring` |

```powershell
docker compose -f deployment/docker-compose.yml up -d --build api
docker compose -f deployment/docker-compose.yml --profile monitoring up -d prometheus
docker compose -f deployment/docker-compose.yml --profile etl run --rm etl
```

## Документация

| Документ | Содержание |
|---|---|
| [docs/requirements.md](docs/requirements.md) | FR/NFR, ML- и бизнес-метрики, матрица рисков |
| [docs/architecture.md](docs/architecture.md) | Компоненты, поток данных, ADR |
| [docs/data_dictionary.md](docs/data_dictionary.md) | Описание всех признаков, классов, производных |
| [docs/experiments.md](docs/experiments.md) | Гипотезы H1–H4, сравнение алгоритмов, импутации |
| [docs/model_card.md](docs/model_card.md) | Назначение, метрики, fairness, ограничения |
| [docs/ab_test_plan.md](docs/ab_test_plan.md) | A/B-методология, McNemar, stopping rules |
| [docs/assumptions.md](docs/assumptions.md) | Допущения и отклонения |
| [docs/defense_script.md](docs/defense_script.md) | 7-минутная речь + Q&A |
| [docs/report.pdf](docs/report.pdf) | Итоговый отчёт (9 стр.) |
| [docs/presentation.pdf](docs/presentation.pdf) | Презентация (15 слайдов) |
| [docs/compliance_checklist.md](docs/compliance_checklist.md) | Соответствие всем блокам задания |

## Ограничения

- Один центр, внешняя валидация не проводилась.
- Возможная **циркулярность разметки**: антитела почти детерминированно соответствуют классам, у Control HLA-B27 положителен в 54.5% случаев. Высокие метрики могут отражать артефакты датасета, а не клиническую силу.
- Recall анкилозирующего спондилита 0.696 ниже целевых 0.75 (top-3 recall для АС = 1.000); precision редкого реактивного артрита 0.617.
- Fairness строго по max (0.111 / 0.120) не выполнена; macro-версия (0.060 / 0.077) в пределах 0.10, bootstrap-CI широкие. Групповые пороги по полу требуют юридической и этической проверки.
- Публичная версия числовых значений обрезана по диапазону → экстраполяция не проверена.
- Это CDSS-прототип, не медицинское изделие; нет проспективного A/B и сертификации.

## Воспроизводимость

- Seed 42 во всех скриптах (`src/utils/seeds.py`).
- `requirements-lock.txt` фиксирует версии зависимостей.
- SHA-256 исходного датасета хранится в метаданных модели, SHA-256 модели — в `artifacts/model.sha256`.
- Сплиты стратифицированы и сохраняются в `data/processed/`.
- Повторный ETL идемпотентен; повторный streaming дедуплицируется по `event_id`.

## Лицензия и цитирование

Датасет распространяется под CC0 1.0. Код проекта создан в учебных целях.

```bibtex
@article{mahdi2025rheumatic,
  title   = {Diagnosis of Rheumatic and Autoimmune Diseases Dataset},
  author  = {Mahdi, M. F. and Jahani, A. and Abd, D. H.},
  journal = {Data in Brief},
  volume  = {60},
  pages   = {111623},
  year    = {2025},
  doi     = {10.1016/j.dib.2025.111623}
}
```
