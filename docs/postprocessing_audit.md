# Post-processing audit: conformal, calibration, abstain, fairness

**Дата:** 2026-12-10T20:35:24 UTC · **Модель:** 1.2.0 · **val/test:** 1813/1813

## 1. Conformal: global vs Mondrian

| Вариант | Покрытие | Мин. покрытие класса | Средний размер набора |
|---|---:|---:|---:|
| Global (LAC) | 0.896 | 0.675 | 1.087 |
| Mondrian | 0.911 | 0.885 | 1.179 |

Per-class coverage (global → Mondrian):

| Класс | Global | Mondrian |
|---|---:|---:|
| rheumatoid_arthritis | 0.977 | 0.909 |
| ankylosing_spondylitis | 0.718 | 0.918 |
| sjogren_syndrome | 0.964 | 0.885 |
| psoriatic_arthritis | 0.925 | 0.899 |
| systemic_lupus_erythematosus | 0.980 | 0.936 |
| reactive_arthritis | 0.675 | 0.935 |
| control | 0.876 | 0.921 |

### LAC vs APS

| Метод | Покрытие | Мин. класс | Средний набор |
|---|---:|---:|---:|
| LAC global | 0.896 | 0.675 | 1.087 |
| LAC Mondrian | 0.911 | 0.885 | 1.179 |
| APS global | 1.000 | 1.000 | 3.446 |
| APS Mondrian | 0.980 | 0.909 | 2.780 |

**Решение:** принято.

## 2. Calibration and abstain

| Метрика | Temperature | Per-class isotonic |
|---|---:|---:|
| ECE | 0.0122 | 0.0074 |
| Brier | 0.0254 | 0.0253 |

- После re-tuning порогов isotonic: macro-recall 0.846 против 0.844 у текущей; Δ recall АС = -0.016.
- **Калибровка:** не принята (ECE улучшается, но ценой recall АС).

Abstain-зона (margin < 0.1651): откладывается 9.0% случаев, среди них ошибок 47.6% против 10.8% среди оставленных; захвачено 78/256 ошибок.

## 3. Fairness: equalized odds с inference

| Атрибут | Max EO | 95% CI | p (permutation) |
|---|---:|---|---:|
| sex | 0.111 | 0.082…0.287 | 0.308 |
| age_group | 0.120 | 0.119…0.333 | 0.652 |

Per-class EO после Holm-поправки (только отклонённые гипотезы):

- sex: нет
- age_group: нет

## 4. Возрастные пороги (поверх половых)

- Целевой класс: `ankylosing_spondylitis`; пороги подбирались на val, проверка на test.
- Test max EO: 0.268 → 0.321; macro-recall 0.844 → 0.839; recall АС 0.696 → 0.765.
- **Решение:** не принято.

## 5. Ограничения

- Проспективный shadow/A-B с врачами и EMR не проводился.
- Fairness-интервалы широкие для редких классов; выводы по ним нестабильны.
- Isotonic-калибровка не принята, если ухудшает recall АС.
