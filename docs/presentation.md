# rheuma-dx: дифференциальная диагностика ревматических и аутоиммунных заболеваний
- Итоговый проект аттестации «Инженер-архитектор в сфере ИИ»
- Вариант «Здравоохранение» · декабрь 2026

---
## Проблема и бизнес-цель
- Врач получает 14 лабораторных показателей, а маркеры 6 ревматических болезней перекрываются
- Нужен не «диагноз от модели», а приоритизация: top-3 гипотезы, объяснение, флаг срочности
- Пропуск болезни опаснее лишней консультации → высокий recall при контролируемом FPR
- Выход: CDSS для ревматолога с SHAP-объяснением каждого ответа
> Подчёркиваем: система не заменяет врача, а сужает пространство гипотез.

---
## Данные
- Mahdi, Jahani, Abd (2025), Data in Brief 60:111623, PMCID PMC12152559, CC0 1.0
- 12 085 записей × 14 признаков × 7 классов; один госпиталь и 3 лаборатории Багдада, 2019–2024
- Дисбаланс 5.52:1 (РА 2 848 против РеА 516), пропуски 9–43% (MNAR)
- HLA-B27, ANA, anti-Ro/La, anti-dsDNA, anti-Sm, anti-CCP, RF, C3/C4, ESR, CRP, возраст, пол
- Честное ограничение: у Control HLA-B27 положителен в 54.5% → возможна циркулярность разметки
> Внешняя валидация обязательна; высокие метрики не доказывают клиническую применимость.

---
## Требования и адаптация метрик
- Вариант «Здравоохранение»: Recall ≥ 0.85, FPR < 0.15, real-time, инференс < 300 мс
- Семь классов и дисбаланс: принят обязательный порог macro-recall ≥ 0.80, macro-FPR < 0.20
- Per-class recall ≥ 0.75 (миноритарные ≥ 0.70), Control FPR < 0.20
- Fairness: equalized-odds difference ≤ 0.10; интерпретируемость SHAP обязательна
- Воспроизводимость: seed 42, lock-файл, SHA-256 модели и датасета
> Обоснование: порог 0.85 достигается только ценой FPR > 0.20 — проверено экспериментально.

---
## Архитектура решения
- Слои данных: raw → cleaned → features → enriched в PostgreSQL, online-кэш в Redis
- Поток: Kafka KRaft, producer из БД, consumer с ручным commit offset после записи
- ML: baseline, Optuna-эксперименты, финальная модель, SHAP, fairness, артефакты с хэшем
- Serving: FastAPI (predict, batch, features, health, info, Prometheus)
- Инфраструктура: Docker Compose, healthchecks, идемпотентный ETL
![Архитектура](architecture.png)

---
## EDA и подготовка данных
- 12 085 × 15; дубликатов нет, выбросов по IQR нет (значения публичной версии обрезаны)
- Пропуски MNAR: anti-Sm 43%, anti-dsDNA 39%, ANA 31%, anti-CCP 27% … ESR 9%
- Spearman: ESR–CRP 0.761, RF–anti-CCP 0.398, C3–C4 0.301
- Кодирование Positive/Negative → 1/0 с сохранением NaN; Normal → Control
- Производные: inflammation_index, crp_esr_ratio, rf_ccp_ratio, complement_ratio, autoantibody_burden, n_missing
- Стратифицированные сплиты 8 459 / 1 813 / 1 813 до импутации (без утечки)

---
## Baseline и эксперименты
- Baseline: LogisticRegression + медианная импутация + class_weight=balanced → val macro-F1 0.792
- 5 алгоритмов + Optuna (8 trials) + 5-fold CV: XGBoost 0.849, LightGBM 0.839, RandomForest 0.839, SVM-RBF 0.814, MLP 0.780
- Лучший XGBoost; RandomForest медленный (67 мс), MLP слабейший
- Сравнение пропусков (LightGBM OOF): native 0.832 > median 0.832 > most_frequent 0.828
![Сравнение моделей](figures/model_comparison.png)

---
## Гипотезы: что подтвердилось, а что нет
- H1: аутоантитела к базовой панели → macro-F1 +6.2 п.п. (p = 0.001) — не опровергнута
- H2: LightGBM native NaN vs LogReg median → recall +0.9 п.п. (p = 0.08) — опровергнута
- H3: class weights → minority recall +4.1 п.п. (p = 0.001, FPR 0.028), но цель была +10 п.п. — опровергнута
- H4: ANA × anti-dsDNA → AUC СКВ +0.102 — не опровергнута
- Отрицательные результаты не переписывались задним числом
> Минимум одна не опровергнута (H1, H4), две честно опровергнуты (H2, H3).

---
## Финальная модель
- XGBoost с параметрами Optuna; нативная обработка NaN; вариант `base` выбран по правилу «худший класс + 0.5·macro»
- Temperature scaling T = 0.568: ECE 0.076 → 0.029, Brier 0.184 → 0.178
- Пороговые правила с floor-штрафом 0.75 под macro-FPR < 0.20 (выбор по validation)
- Test: macro-recall 0.844, macro-F1 0.838, macro-FPR 0.027, ROC-AUC 0.988, PR-AUC 0.941
- Top-3 recall 0.9997; Mondrian conformal (α=0.10): покрытие 0.911, минимум по классу 0.885, средний набор 1.18
- Abstain-зона: 9% случаев с margin < 0.165, среди них 47.6% ошибок против 10.8% оставленных
- Fairness-постобработка: порог АС по полу, max EO 0.178 → 0.111
- p95 инференса с SHAP: 10.1 мс (цель < 300 мс)
> Пороги повышают recall ценой F1 — осознанный клинический выбор. Врач видит top-3, где истинный класс почти всегда присутствует.

---
## Результаты по классам
- Recall: СКВ 0.985, Шёгрен 0.932, ПсА 0.858, РА 0.843, Control 0.838, РеА 0.753
- Худший класс: анкилозирующий спондилит (recall 0.696) — путается с РА и ПсА
- Главные путаницы: АС→РА (94), АС→ПсА (33), Control→Шёгрен (32), ПсА→АС (23)
- Top-3 recall = 1.000 для всех классов, кроме РА (0.998)
- Цель per-class ≥ 0.75 не достигнута только для АС; ≥ 0.70 недобрано 0.4 п.п.
![Матрица ошибок](figures/v11_confusion_matrix.png)

---
## Объяснимость: SHAP
- Топ-признаки: ESR 0.693, CRP 0.407, RF 0.279, anti-CCP 0.220, C3 0.181, HLA-B27 0.151, C4 0.147
- Клинически согласуется: СКВ → C3/C4, РА → RF/anti-CCP, АС/РеА → HLA-B27
- API возвращает top-5 вкладов с направлением для каждого пациента
- Глобальные beeswarm и локальные примеры: artifacts/shap/
![SHAP](figures/shap_global_importance.png)

---
## Fairness и ограничения
- Max equalized-odds difference: пол 0.111 (было 0.178), возраст 0.120
- Macro EO: 0.060 / 0.077; строгий порог 0.10 по max не выполнен
- Bootstrap 95% CI для max EO: [0.078; 0.309] и [0.122; 0.342] — оценка нестабильна из-за малых подгрупп
- Применены групповые пороги для АС по полу (требуют юридической проверки)
- Один центр, нет внешней валидации; возможная циркулярность разметки
- Recall АС 0.696 ниже цели; редкий РеА имеет precision 0.62
> Следующий шаг: групповые калибровки, внешняя валидация, мониторинг дрейфа.

---
## Инженерная реализация
- Feature store: Postgres (типизированные признаки + JSONB + point-in-time history) и Redis (TTL)
- Kafka: идемпотентный producer, consumer group, commit только после записи в БД и Redis, DLQ
- FastAPI: Pydantic v2, request-id, Prometheus, degraded-режим, проверка SHA-256 модели
- Docker Compose: Postgres, Redis, Kafka KRaft, API, ETL, Prometheus + healthchecks
- Тесты: 60+ unit/integration, покрытие 79%, интеграционные с реальными Postgres/Redis
- Git: фазовая история в conventional commits

---
## A/B-план и следующие шаги
- Champion LogReg vs challenger XGBoost; primary metric — macro-recall на подтверждённых случаях
- Shadow-режим 2 недели → рандомизированный A/B 4–6 недель
- McNemar, ψ ≈ 0.18, δ = 0.05 → n ≈ 680 подтверждённых случаев; power 0.80
- Guardrails: FPR, p95, urgent precision, fairness; stopping rules O'Brien–Fleming
- Дальше: внешняя валидация, групповые пороги, Grafana/Evidently, FHIR-адаптер, сертификация CDSS

---
## Итог
- Полный end-to-end контур: данные → ETL → feature store → ML → API → Docker → мониторинг → документация
- Реальные метрики: macro-recall 0.844, FPR 0.027, ROC-AUC 0.988, top-3 recall 0.9997, p95 10.1 мс
- Mondrian conformal: покрытие 0.911 (минимум по классу 0.885) при среднем размере 1.18
- Честно зафиксированы ограничения: АС recall, fairness, циркулярность датасета
- Воспроизводимость: seed 42, lock-файл, SHA-256, идемпотентные пайплайны
- Спасибо! Вопросы?
