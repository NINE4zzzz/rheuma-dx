# Offline A/B: LogReg (champion) vs XGBoost (challenger)

**Дата:** 2026-12-10T19:50:33 UTC · **Дизайн:** Phase 0 offline paired comparison on the held-out test split · **n = 1813**

> Проспективный shadow/A-B с врачами и EMR в этом окружении провести нельзя. Выполнена офлайн-фаза 0 по заранее описанному плану: парное сравнение на holdout, McNemar, bootstrap-CI, guardrails и подгруппы.

## 1. Primary: macro-recall

| Модель | Macro-recall | Macro-F1 | Macro-FPR | Top-3 hit rate |
|---|---:|---:|---:|---:|
| Champion (LogReg, argmax) | 0.8244 | 0.7913 | 0.0337 | 0.9939 |
| Challenger (XGBoost, thresholds) | 0.8436 | 0.8379 | 0.0267 | 0.9994 |

- Δ macro-recall = **+1.93 п.п.** (95% bootstrap CI -0.04…+3.97); P(Δ ≤ 0) = 0.0279.
- McNemar (top-3 hit): b = 0, c = 10, **p = 0.001953**.
- McNemar (top-1): b = 108, c = 191, p = 1.83e-06.
- Cohen's h (top-3) = 0.109; NNT = 181.3.

## 2. Guardrails

| Guardrail | Champion | Challenger | Статус challenger |
|---|---|---|---|
| Macro-FPR ≤ 0.20 | 0.0337 | 0.0267 | ✅ |
| Control FPR ≤ 0.20 | ✅ | ✅ | ✅ |
| p95 latency < 300 мс | 6.4 мс | 4.0 мс | ✅ |
| «Неуверенные» ответы < 10% (proxy) | 6.0% | 2.5% | ✅ |
| Urgent precision ≥ 0.50 | н/д | н/д | ⚪ не измеримо офлайн |

### Fairness (equalized odds)

| Атрибут | Champion max | Challenger max | Challenger macro | Guardrail ≤ 0.10 |
|---|---:|---:|---:|---|
| Пол | 0.090 | 0.111 | 0.060 | ⚠️ |
| Возраст | 0.116 | 0.120 | 0.076 | ⚠️ |

## 3. Решение по заранее заданным критериям

| Критерий | Статус |
|---|---|
| Phase 0: challenger не хуже по macro-recall и FPR < 0.20 | ✅ |
| Прирост macro-recall ≥ 5 п.п. | ❌ (+1.93 п.п.) |
| McNemar p < 0.05 (top-3) | ✅ (p = 0.001953) |
| Stop-guardrails не нарушены | ✅ |
| Clinician acceptance не ниже | ⚪ не измеримо офлайн |

**Итог:** Phase 0 пройдена (challenger не хуже по macro-recall, FPR < 0.20), но финальный критерий +5 п.п. не выполнен (+1.93 п.п.); финальное решение требует shadow-фазы с clinician acceptance.

## 4. Ограничения

- Проспективные фазы 1-2 (shadow и рандомизация encounter) не могут быть проведены без реальных врачей и EMR.
- Clinician acceptance и urgent precision недоступны на открытом датасете.
- Тестовая выборка использовалась для финальной оценки; это offline-сравнение, а не подтверждение в клинике.
- Rare-class recall имеет широкие доверительные интервалы (реактивный артрит: n=77).
