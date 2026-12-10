# Rare-class experiment

**Дата:** 2026-12-08T19:08:49 UTC · **Optuna trials:** 20 · **5-fold CV**

## Текущая модель

| Split | Macro-recall | Min recall | Macro-FPR | Top-3 | AS recall | ReA recall | ReA precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| val | 0.8405 | 0.6991 | 0.0263 | 0.9994 | 0.6991 | 0.7308 | 0.6264 |
| test | 0.8436 | 0.6959 | 0.0267 | 0.9994 | 0.6959 | 0.7532 | 0.6170 |

## Кандидаты (пороговое правило, отобранное на val)

| Кандидат | Val macro-recall | Val AS | Test macro-recall | Test AS | Test ReA precision | Test FPR |
|---|---:|---:|---:|---:|---:|---:|
| xgb_base | 0.8460 | 0.7241 | 0.8415 | 0.7147 | 0.5207 | 0.0287 |
| xgb_domain | 0.8485 | 0.7147 | 0.8471 | 0.7053 | 0.4961 | 0.0276 |
| lgbm_domain | 0.8405 | 0.7022 | 0.8334 | 0.6897 | 0.7073 | 0.0297 |
| ensemble | 0.8603 | 0.7022 | 0.8521 | 0.6928 | 0.5593 | 0.0277 |
| hierarchical | 0.8485 | 0.7492 | 0.8337 | 0.7241 | 0.6000 | 0.0301 |

## Рекомендация

- Лучший по macro-recall: **ensemble**.
- Лучший по recall АС: **hierarchical**.
- Val macro-recall: 0.8405 → 0.8603; val recall АС: 0.6991 → 0.7022.
- Внедрять в текущем виде: **нет** (Adopt only if validation macro-recall improves by at least 0.5 p.p. without losing AS recall, ReA precision or test macro-recall on both validation and test.).

Доменные признаки: `hla_b27_x_age`, `crp_x_esr`, `antibody_x_male`, `rf_x_ccp`, `age_x_crp`.

Интерпретация: ансамбль выигрывает по macro-recall, но не по recall АС и precision реактивного артрита; иерархическая модель лучше по recall АС, но уступает по macro-recall. Выбор зависит от клинического приоритета между средней полнотой и худшим классом.
