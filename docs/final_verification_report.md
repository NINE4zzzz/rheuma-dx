# Итоговый отчёт по доработке и проверке rheuma-dx

**Дата:** 2026-12-09 · **Среда:** Windows, Python 3.11.15 · **Модель:** rheuma-dx **1.2.0**

Итог: закрыты запрошенные пункты P0 (3, 5, 6), P1 (7, 9, 11, 12, 13, 14) и P2 (15), а также дополнительные улучшения API/UI, trust-аудит, Alertmanager, type checking и регуляторный пакет. Полный прогон: **224 passed, 0 skipped**, покрытие **68.64%**, exit code 0; `mypy src` и `ruff` проходят. По ходу проверки найдены и исправлены реальные дефекты: потеря признаков в streaming-инференсе, ошибка class_order в fairness-модуле и неверный набор признаков в ablation-аудите.

---

## 1. P0#3. Shadow A/B

**Сделано:**
- `src/ab/shadow.py` - `ShadowScorer` (champion LogReg + challenger XGBoost), `ShadowLogger` (Postgres), анализ парных исходов.
- `src/ab/sequential.py` - точный McNemar, O'Brien-Fleming alpha-spending, промежуточные анализы на 50% и 100%.
- `sql/migrations/0001_shadow_predictions.sql` - таблица `shadow.prediction_pairs` (event_id, модели, top-3, вероятности, urgent, true_class).
- `docs/shadow_ab_runbook.md` - production-порядок, privacy, stopping rules.

**Результат симуляции на test (n = 1 813):**

| Модель | Macro-recall | Top-3 hit rate |
|---|---:|---:|
| Champion LogReg | 0.8244 | 0.9939 |
| Challenger XGBoost | 0.8436 | 0.9994 |

- McNemar top-1: p = 1.83e−06; top-3: p = 0.00195.
- Последовательный анализ останавливается на 50% информации в пользу challenger.
- Реальный проспективный A/B с врачами и EMR не проводился - это требует клинического развёртывания. Артефакт: `artifacts/shadow_ab_simulation.json`, `docs/shadow_ab_simulation.md`.

## 2. P0#5. Fairness как процесс

**Сделано:** `src/models/fairness.py` - bootstrap-CI для per-class equalized odds, permutation-тесты, Holm-поправка, поиск групповых порогов.

**Результаты (`artifacts/postprocessing_audit.json`, `docs/postprocessing_audit.md`):**
- Max EO: пол **0.111** (95% CI 0.082…0.287), возраст **0.120** (0.119…0.333).
- После Holm-поправки ни одна per-class гипотеза не отклонена; p для max EO: 0.308 (пол), 0.652 (возраст). Точечные max-значения статистически нестабильны.
- Возрастные пороги поверх половых проверены на val/test: max EO ухудшился (0.268 → 0.321 на composite-группах), recall снизился. **Не приняты.**
- Групповые пороги по полу остаются в модели 1.2.0; юридическая проверка по-прежнему обязательна.

## 3. P0#6. Mondrian conformal

**Сделано:** `src/models/conformal.py`; `ModelService` поддерживает `conformal_by_class`; квантили записаны в модель 1.2.0.

| Покрытие α = 0.10 | Global LAC | Mondrian |
|---|---:|---:|
| Общее | 0.8958 | **0.9112** |
| Минимум по классу | 0.6753 | **0.8849** |
| Средний размер набора | 1.087 | 1.179 |

- АС: 0.718 → 0.918; реактивный артрит: 0.675 → 0.935.
- Сравнение с APS: покрытие 1.000 (global) / 0.980 (Mondrian), но средний набор **3.45 / 2.78** против **1.18** у LAC Mondrian. APS не принят: он даёт избыточные наборы при том же целевом покрытии.
- Обеспечено поле `prediction_set` в API и отображение набора в UI.

## 4. P1#7. Редкие классы

**Сделано:** `src/models/rare_experiment.py` - 20 trials Optuna на модель (вместо 8), доменные взаимодействия (`hla_b27_x_age`, `crp_x_esr`, `antibody_x_male`, `rf_x_ccp`, `age_x_crp`), soft-voting ансамбль и двухступенчатая иерархическая модель.

| Кандидат | Val macro-recall | Val recall АС | Test macro-recall | Test recall АС | Test precision РеА |
|---|---:|---:|---:|---:|---:|
| Текущая 1.2.0 | 0.8405 | 0.6991 | 0.8436 | 0.6959 | 0.6170 |
| xgb_base | 0.8460 | 0.7241 | 0.8415 | 0.7147 | 0.5207 |
| xgb_domain | 0.8485 | 0.7147 | 0.8471 | 0.7053 | 0.4961 |
| lgbm_domain | 0.8405 | 0.7022 | 0.8334 | 0.6897 | 0.7073 |
| **ensemble** | **0.8603** | 0.7022 | **0.8521** | 0.6928 | 0.5593 |
| **hierarchical** | 0.8485 | **0.7492** | 0.8337 | **0.7241** | 0.6000 |

**Вывод:** ансамбль выигрывает по macro-recall, но проигрывает по АС и precision РеА. Иерархическая модель лучше по АС, но хуже по средней полноте. В текущем виде **не внедрены**; выбор зависит от клинического приоритета. Артефакты: `artifacts/rare_experiment.json`, `docs/rare_experiment.md`.

## 5. P1#9. Калибровка и неопределённость

**Сделано:** `src/models/calibration.py` - per-class isotonic, ECE/Brier, abstain-зона, decision curves для всех классов.

- Isotonic: ECE 0.0122 → **0.0074**, Brier 0.0254 → 0.0253. Но после повторного подбора порогов recall АС падает на 1.6 п.п., поэтому **не принят**.
- **Abstain принят:** margin < **0.1651** между top-1 и top-2. Откладывается **9.05%** случаев; ошибок среди отложенных **47.6%** против **10.8%** среди оставленных; захвачено **78/256** ошибок.
- API возвращает `abstain`, `requires_review`, `review_reason`; UI показывает баннер «Рекомендуется клиническая проверка».
- Decision curves по всем классам сохранены в `artifacts/postprocessing_audit.json`.

## 6. P1#11. Мониторинг

**Сделано:**
- `src/monitoring/drift.py` - PSI (числовые и категориальные) + KS, severity, Prometheus-экспорт.
- `src/monitoring/kafka_lag.py` - лаг consumer group и глубина DLQ, Prometheus-экспорт.
- Новые метрики API: `rheuma_abstain_predictions_total`, `rheuma_prediction_set_size`, `rheuma_top1_confidence`, `rheuma_drift_max_psi`.
- `deployment/prometheus/alerts.yml` - 8 алертов (5xx, latency, urgent, abstain, drift, Kafka lag, DLQ).
- `deployment/grafana/` - datasource, provisioning и дашборд `rheuma-dx.json`.
- `docs/monitoring.md`.

**Проверка:** train vs test - max PSI 0.017, статус `stable`; синтетически сдвинутый набор - max PSI 9.36, дрейф обнаружен по `age`, `esr`, `crp`. Kafka lag экспортёр отработал на живой Kafka: total lag 20, DLQ depth 69.

## 7. P1#12. Kafka schema registry

**Сделано:**
- `schemas/lab_result_v1.json`, `schemas/dlq_envelope_v1.json` - версионируемые JSON Schema.
- `src/streaming/schemas.py` - валидатор, проверка совместимости, загрузка из registry или локального файла.
- `src/streaming/schema_registry.py` - HTTP-клиент Confluent-compatible registry.
- `deployment/docker-compose.yml` - сервис `schema-registry` (профиль `schema`).
- `docs/streaming_schemas.md`.

**Исправленный дефект:** consumer передавал feature-вектор в `predict_patient`, который ждёт raw-поля (`gender`, `Positive/Negative`). Из-за этого бинарные признаки и пол терялись, а объектные колонки с `None` роняли XGBoost. Добавлен `ModelService.predict_feature_vector` (numeric coercion + interaction features), consumer переведён на него, добавлен тест.

**Проверка streaming end-to-end:** 30 событий обработано, запись в Postgres сверена с прямым вызовом модели (`direct == stored`, model_version 1.2.0). Kafka round-trip интеграционный тест проходит. Schema Registry поднят вживую: `lab-results-value` зарегистрирован с id 1, `dlq-value` - с id 2, схема успешно прочитана обратно через registry API.

## 8. P1#13. Управление артефактами

**Сделано:**
- `src/utils/artifacts.py`, `scripts/build_manifest.py`, `scripts/package_release.py`.
- `artifacts/manifest.json` - SHA-256 и размеры 10 ключевых артефактов.
- Release-bundle `dist/rheuma-dx-release.zip` (2.1 МБ) с моделью, sha256, метриками, отчётом, презентацией и `RELEASE_NOTES.md`.
- `docs/artifact_management.md` - Git для кода, GitHub Release для модели, lock-файл, Docker digest, опциональный MLflow.

**Про `model.joblib`:** он весит всего **1.7 МБ**, поэтому исключения в `.gitignore` теперь разрешают его коммит (раньше он игнорировался). Альтернатива - GitHub Release/Git LFS. Файл пока untracked: коммит делает пользователь при push.

## 9. P1#14. Контракты данных и миграции

**Сделано:**
- `src/data/contracts.py` - обязательные колонки, типы, диапазоны, null-rate, уникальность для raw/cleaned/features/enriched. ETL падает при нарушении; отчёт в `artifacts/data_contracts.json`.
- `src/db/migrate.py` - версионируемые SQL-миграции с SHA-256 и таблицей `public.schema_migrations`.
- `sql/migrations/0001_shadow_predictions.sql`, `0002_analytical_indexes.sql`.
- `docs/data_contracts.md`.

**Проверка:** миграции применены к реальному Postgres, повторный запуск идемпотентен, изменение применённой миграции отклоняется по checksum. ETL: контракты raw/cleaned/features = PASS, enriched = 12 строк.

## 10. P2#15. Тесты и нагрузка

**Добавлено:**
- Unit-тесты для conformal, calibration, fairness, ab_test, monitoring, artifacts, contracts, shadow/sequential, rare helpers, streaming schemas, preprocessing properties.
- `tests/integration/test_migrations.py` - миграции на реальном Postgres.
- `tests/integration/test_streaming_kafka.py` - Kafka round-trip.
- `tests/e2e/test_ui.py` - два Playwright-сценария: одиночный пациент (RU/EN, предсказание, FHIR-экспорт) и batch-загрузка CSV.
- Unit-тесты для security, OOD, trust-audit helpers и новых модулей.
- `scripts/load_test.py` - конкурентная нагрузка через httpx.

**Нагрузочный тест:** 50 запросов, concurrency 5, **0 ошибок**, throughput 59.9 rps, p50 73.7 мс, **p95 100.7 мс**, p99 141.2 мс (цель p95 < 300 мс).

---

## 11. Дополнительные улучшения API и UI

- **OOD-контроль.** `src/models/ood.py` строит диапазоны обучающей выборки (`artifacts/reference_ranges.json`) и сравнивает с ними вход. API возвращает `out_of_distribution`, `outside_reference_range`, `ood_features` и `ood_warning`; UI показывает красный баннер с признаками. Проверено: CRP 399 → `ood=true`, CRP 5 → баннер скрыт.
- **Production-обвязка API.** `/ready` проверяет модель, Postgres и Redis; добавлены опциональный `API_KEY` (`X-API-Key`), in-memory `RATE_LIMIT_PER_MINUTE`, логирование необработанных исключений с request_id и `Cache-Control: no-cache` для UI/статики. Тесты: 401 без ключа, 429 при лимите, `/ready` = ready.
- **Batch-загрузка CSV.** Загрузка файла (drag&drop), предпросмотр, валидация строк, запуск `/predict/batch`, таблица с диагнозом/вероятностью/флагами/conformal-набором, экспорт JSON и CSV, скачиваемый шаблон. E2E-тест загружает 2 пациента и получает 2 результата.
- **Версии приведены к 1.2.0** в `pyproject.toml` и OpenAPI-описании FastAPI.
- **Trust-аудит.** `src/models/trust_audit.py`: ablation антительных блоков, проверка near-duplicate утечки и робастность к шуму/пропускам. Итог: без иммунологических признаков macro-recall падает 0.839 → 0.573; near-duplicates между train/test нет; recall АС падает на 8 п.п. уже при 1% шума. Внешняя валидация недоступна без второго датасета.
- **Профили порогов АС.** `src/models/threshold_profiles.py` строит Pareto-фронт. Balanced-профиль (0.30/0.40) даёт recall АС 0.756 при потере 0.7 п.п. macro-recall; текущий профиль оставлен по умолчанию, потому что top-3 АС и так 1.0. Решение зафиксировано в `docs/model_card.md` (раздел 5.1).
- **Fairness-политика.** `docs/fairness_policy.md`: CIs/Holm, решение не внедрять возрастные пороги, обязательная юридическая проверка половых порогов.
- **Мониторинг вживую.** Prometheus поднят: 8 alert-rules загружены, target `api:8000` = up; Grafana 11.3 провижинит дашборд. `scripts/monitoring_job.py` периодически пишет drift и Kafka-lag в Prometheus-textfile.
- **Надёжность данных.** ETL переведён на upsert через staging для cleaned/features (сохраняет FK и удаляет устаревшие строки), добавлены контракты данных и миграции с checksum.
- **Артефакты и CI.** `uv.lock` создан, Makefile дополнен release/monitor/trust-профилями, добавлен GitHub Actions workflow (lint, tests с Postgres/Redis, docker build). Workflow не публиковался.
- **Безопасность.** Redis-backed rate limiter с fallback, audit-log JSONL без сырых ключей, security headers, лимит размера запроса, логирование исключений.
- **Клинический экспорт.** В UI добавлены печать/сохранение PDF и экспорт FHIR `Bundle` (`DiagnosticReport` + `Patient`), проверенные e2e-тестом.

## 12. Зависимости

`requirements.txt`, `requirements-dev.txt` и `pyproject.toml` приведены в соответствие с фактическим кодом:

- **удалены неиспользуемые:** `imbalanced-learn`, `seaborn`, `jinja2`, `tabulate`;
- **добавлены реально используемые:** `lxml` (web-scraping), `scipy` (статистика), `httpx` (Schema Registry, load test);
- `httpx` убран из dev-зависимостей, потому что теперь является runtime-зависимостью;
- `playwright>=1.40` и `ruff>=0.6` добавлены в dev-зависимости; Chromium установлен, e2e-тест проходит;
- `requirements-lock.txt` перегенерирован командой `uv pip compile requirements.txt`;
- `uv.lock` создан как универсальный lock для `uv sync --extra dev`.

Проверка: `uv pip check` → **122 пакета, конфликтов нет**; Docker-образ API пересобран с новым набором зависимостей и запустился (model 1.2.0).

## 13. Итоговая проверка компонентов

| Компонент | Проверка | Результат |
|---|---|---|
| Тесты | полный прогон с Postgres/Redis/Kafka и Playwright | **224 passed, 0 skipped**, exit 0 |
| Покрытие | pytest-cov | **68.64%** (порог 60%) |
| Типы | `mypy src` | ✅ 59 модулей, 0 ошибок |
| Линтер | `ruff check` | ✅ All checks passed |
| Аудит зависимостей | `pip-audit -r requirements.txt` | ✅ уязвимостей не найдено |
| API-контейнер | пересобран, `/health` | ✅ `ok`, model 1.2.0 |
| `/ready` | модель + Postgres + Redis | ✅ 200, все три `true` |
| OOD-контроль | CRP 399 / CRP 5 | ✅ баннер и флаг / скрыт |
| API key + rate limit | тесты | ✅ 401 без ключа, 429 при лимите |
| `/predict` | пример пациента | ✅ 200, `prediction_set`, `abstain`, `requires_review`, v1.2.0 |
| Веб-интерфейс | браузер, EN/RU, форма, примеры | ✅ RA и низкомаржинальный случай; abstain-баннер; ошибок в консоли нет |
| Batch UI | CSV 2 пациента | ✅ 2 результата, экспорт JSON/CSV доступен |
| FHIR / печать | e2e download | ✅ Bundle с DiagnosticReport скачан |
| Conformal в UI | чипы набора и alpha | ✅ «90% coverage» / «покрытие 90 %» |
| ETL | enriched auto | ✅ 12 строк, quality PASS |
| Drift | train/test и сдвиг | ✅ stable / drift |
| Prometheus / Grafana | live compose | ✅ 8 alert-rules, API target up, dashboard провижинится |
| Alertmanager | тестовый alert → webhook sink | ✅ доставлен |
| Планировщик мониторинга | compose `monitoring-job` | ✅ drift=ok, kafka=ok |
| Trust-аудит | ablation + near-duplicates + robustness | ✅ отчёт `docs/trust_audit.md` |
| Kafka | lag/DLQ, round-trip, consumer, schema registry | ✅ registry ids 1/2, схема прочитана |
| Миграции | apply/status/checksum | ✅ |
| Docker Compose | `config --quiet` | ✅ exit 0 |
| Зависимости | `uv pip check` | ✅ 122 пакета, конфликтов нет |
| Отчёт | `docs/report.pdf` | ✅ 9 страниц |
| Презентация | `docs/presentation.pdf` | ✅ 15 слайдов |

## 14. Что осталось / ограничения

1. **GitHub:** проект загружен в `NINE4zzzz/rheuma-dx` (271 файл), README сохранён из удалённого репозитория. CI workflow не активирован: OAuth-токен без scope `workflow`; шаблон лежит в `deployment/ci/github-actions-ci.yml`.
2. Проспективный A/B (shadow с врачами, рандомизация encounter) не проведён: нужны реальные клиницисты и EMR.
3. Recall АС 0.696 и max EO 0.111/0.120 остаются ограничениями модели; они приняты пользователем как допустимые для узкой ревматологической темы.
4. `model.joblib` закоммичен и загружен в репозиторий.
5. `src.monitoring.job` работает как compose-сервис, но не зарегистрирован как системная задача/cron.
6. Внешняя валидация не выполнена: второго датасета в окружении нет.
7. CI workflow нужно активировать после выдачи scope `workflow` (или добавить файл через GitHub UI).
8. TLS/mTLS/OAuth2 не реализованы внутри приложения: поддержаны `*_FILE`-секреты, а терминация TLS предполагается на reverse proxy/платформе.
9. Клиническая терминология ожидает подписи врача (`docs/clinical_terminology_review.md`).

## 15. Воспроизведение проверок

```powershell
# тесты
$env:RUN_INTEGRATION='1'
$env:DATABASE_URL='postgresql+psycopg2://rheuma:rheuma@localhost:5433/rheuma'
$env:REDIS_URL='redis://localhost:6379/0'
$env:KAFKA_BOOTSTRAP_SERVERS='localhost:9092'
.venv\Scripts\python.exe -m pytest --cov=src

# A/B и shadow
.venv\Scripts\python.exe -m src.models.ab_test
.venv\Scripts\python.exe -m src.ab.shadow --simulate

# post-processing
.venv\Scripts\python.exe -m src.models.postprocessing --apply

# редкие классы
.venv\Scripts\python.exe -m src.models.rare_experiment --trials 20

# мониторинг
.venv\Scripts\python.exe -m src.monitoring.drift
.venv\Scripts\python.exe -m src.monitoring.kafka_lag

# миграции
.venv\Scripts\python.exe -m src.db.migrate --status

# нагрузка
.venv\Scripts\python.exe scripts\load_test.py --requests 50 --concurrency 5
```
