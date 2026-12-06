"""Generate the four analysis notebooks as valid .ipynb files.

Usage::

    python scripts/build_notebooks.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

BOOTSTRAP = """\
import os, sys
from pathlib import Path

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.utils.seeds import set_seed
set_seed(42)
pd.set_option("display.max_columns", 50)
"""


def md(text: str):
    return new_markdown_cell(text)


def code(text: str):
    return new_code_cell(text)


def write(path: Path, cells: list) -> None:
    nb = new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python", "version": "3.11"},
        },
    )
    nbformat.write(nb, path)
    print(f"wrote {path}")


def data_preparation() -> list:
    return [
        md(
            "# 01. Подготовка данных\n\n"
            "**Проект:** rheuma-dx - дифференциальная диагностика ревматических и аутоиммунных заболеваний.\n\n"
            "**Датасет:** Mahdi et al. (2025), Data in Brief 60:111623, PMCID PMC12152559; "
            "12 085 записей, 14 лабораторных признаков, 7 классов. CC0 1.0.\n\n"
            "Цель ноутбука: EDA, анализ пропусков и дисбаланса, очистка, производные признаки "
            "и стратифицированное разбиение train/val/test."
        ),
        code(BOOTSTRAP),
        md("## 1. Загрузка исходного файла"),
        code(
            "from src.data.preprocessing import load_raw_excel, RAW_TO_CANONICAL\n\n"
            "raw = load_raw_excel()\n"
            "print(raw.shape)\n"
            "raw.head()"
        ),
        code("raw.info()"),
        md("## 2. EDA: структура и статистики"),
        code("raw.describe(include='all').T"),
        code(
            "numeric_cols = ['Age', 'ESR', 'CRP', 'RF', 'Anti-CCP', 'C3', 'C4']\n"
            "raw[numeric_cols].describe().T"
        ),
        md("### 2.1 Баланс классов (7 классов)"),
        code(
            "counts = raw['Disease'].value_counts()\n"
            "display(counts)\n"
            "display((counts / len(raw) * 100).round(2))\n"
            "ax = counts.plot(kind='bar', figsize=(9, 4), color='#2f6f9f')\n"
            "ax.set_title('Class distribution (7 classes)')\n"
            "ax.set_ylabel('patients')\n"
            "plt.tight_layout(); plt.show()\n"
            "print('imbalance ratio:', round(counts.max() / counts.min(), 2))"
        ),
        md(
            "Вывод: выраженный дисбаланс - самый частый класс (ревматоидный артрит) "
            "встречается в разы чаще реактивного артрита. Это определяет выбор macro-метрик "
            "и class-weighted обучения."
        ),
        md("### 2.2 Пропуски (ключевой аспект датасета)"),
        code(
            "missing = raw.isna().mean().sort_values(ascending=False) * 100\n"
            "display(missing.round(2))\n"
            "fig, ax = plt.subplots(figsize=(10, 4))\n"
            "missing.plot(kind='bar', ax=ax, color='#c0392b')\n"
            "ax.set_ylabel('missing, %'); ax.set_title('Missing rate per column')\n"
            "plt.tight_layout(); plt.show()"
        ),
        code(
            "# Карта пропусков (первые 400 строк, отсортированные по числу пропусков)\n"
            "order = raw.isna().sum(axis=1).sort_values(ascending=False).index[:400]\n"
            "fig, ax = plt.subplots(figsize=(12, 4))\n"
            "ax.imshow(raw.loc[order].isna().to_numpy(), aspect='auto', cmap='Greys')\n"
            "ax.set_xticks(range(len(raw.columns)), raw.columns, rotation=60, ha='right')\n"
            "ax.set_ylabel('row (sorted by #missing)')\n"
            "ax.set_title('Missingness map')\n"
            "plt.tight_layout(); plt.show()"
        ),
        md(
            "Пропуски не случайны: они отражают клиническую практику (врач назначает антитело "
            "только при подозрении). Поэтому для финальной модели используется нативный "
            "handling пропусков в LightGBM, а для baseline - медианная импутация."
        ),
        md("### 2.3 Корреляции (Spearman)"),
        code(
            "corr = raw.drop(columns=['Disease']).corr(numeric_only=True, method='spearman')\n"
            "fig, ax = plt.subplots(figsize=(10, 8))\n"
            "im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)\n"
            "ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha='right')\n"
            "ax.set_yticks(range(len(corr)), corr.columns)\n"
            "fig.colorbar(im, ax=ax, fraction=0.046)\n"
            "ax.set_title('Spearman correlation')\n"
            "plt.tight_layout(); plt.show()\n"
            "corr.round(2)"
        ),
        md("### 2.4 Выбросы (правило IQR)"),
        code(
            "out = {}\n"
            "for c in numeric_cols:\n"
            "    q1, q3 = raw[c].quantile([0.25, 0.75])\n"
            "    iqr = q3 - q1\n"
            "    out[c] = int(((raw[c] < q1 - 1.5 * iqr) | (raw[c] > q3 + 1.5 * iqr)).sum())\n"
            "pd.Series(out).sort_values(ascending=False)"
        ),
        md(
            "Значения датасета уже ограничены физиологичными диапазонами (публичная версия "
            "обрезана), поэтому экстремальных выбросов мало. В пайплайне применяются "
            "проверки допустимых диапазонов, а не удаление строк."
        ),
        md("## 3. Очистка и производные признаки"),
        code(
            "from src.data.preprocessing import clean_dataset, add_derived_features\n\n"
            "cleaned, qc = clean_dataset(raw)\n"
            "print({k: v for k, v in qc.items() if k not in ('missing_rate', 'class_counts')})\n"
            "cleaned.head()"
        ),
        code(
            "prepared = add_derived_features(cleaned)\n"
            "derived = ['crp_esr_ratio', 'inflammation_index', 'rf_ccp_ratio', 'complement_ratio', 'autoantibody_burden', 'n_missing']\n"
            "prepared[derived].describe().T"
        ),
        md("## 4. Стратифицированное разбиение"),
        code(
            "from src.data.make_dataset import main as make_dataset_main\n\n"
            "make_dataset_main()  # пересоздаёт data/processed/{train,val,test}.csv (seed=42)"
        ),
        code(
            "from src.data.preprocessing import load_splits, load_split_metadata\n\n"
            "train, val, test = load_splits()\n"
            "print(len(train), len(val), len(test))\n"
            "display(load_split_metadata())"
        ),
        md(
            "## 5. Выводы\n\n"
            "- 12 085 записей, 7 классов, дисбаланс учитывается macro-метриками.\n"
            "- Пропуски 9-43% - свойство данных; сравнение стратегий импутации вынесено в ноутбук 03.\n"
            "- Дубликатов нет; бинарные признаки закодированы 1/0 с сохранением NaN.\n"
            "- Сплиты стратифицированы и зафиксированы (seed 42), тест не используется при обучении."
        ),
    ]


def baseline_model() -> list:
    return [
        md(
            "# 02. Baseline-модель\n\n"
            "Logistic Regression с медианной импутацией, масштабированием и `class_weight='balanced'`. "
            "Это **champion** в A/B-плане, с которым сравниваются challenger-модели."
        ),
        code(BOOTSTRAP),
        code(
            "from src.data.preprocessing import load_splits, get_feature_target\n"
            "from src.models.evaluation import encode_target, compute_metrics, CLASS_ORDER\n"
            "from src.models.train_baseline import build_baseline\n\n"
            "train, val, test = load_splits()\n"
            "X_train, y_train = get_feature_target(train)\n"
            "X_val, y_val = get_feature_target(val)\n"
            "X_test, y_test = get_feature_target(test)\n"
            "y_train, y_val, y_test = encode_target(y_train), encode_target(y_val), encode_target(y_test)\n"
            "model = build_baseline().fit(X_train, y_train)\n"
            "print('fitted')"
        ),
        code(
            "import pandas as pd\n"
            "rows = []\n"
            "for name, X, y in [('val', X_val, y_val), ('test', X_test, y_test)]:\n"
            "    proba = model.predict_proba(X)\n"
            "    m = compute_metrics(y, proba.argmax(1), proba)\n"
            "    rows.append({'split': name, 'macro_f1': m['macro_f1'], 'macro_recall': m['macro_recall'],\n"
            "                 'macro_fpr': m['macro_fpr_ovr'], 'roc_auc': m['roc_auc_ovr_macro'], 'accuracy': m['accuracy']})\n"
            "pd.DataFrame(rows).round(4)"
        ),
        code(
            "from sklearn.metrics import classification_report\n\n"
            "proba_test = model.predict_proba(X_test)\n"
            "print(classification_report(y_test, proba_test.argmax(1), target_names=CLASS_ORDER, digits=3, zero_division=0))"
        ),
        md("## Анализ ошибок"),
        code(
            "errors = pd.DataFrame({'true': [CLASS_ORDER[i] for i in y_test],\n"
            "                       'pred': [CLASS_ORDER[i] for i in proba_test.argmax(1)],\n"
            "                       'confidence': proba_test.max(1)})\n"
            "errors = errors[errors['true'] != errors['pred']]\n"
            "errors.groupby(['true', 'pred']).size().sort_values(ascending=False).head(12)"
        ),
        code(
            "from src.models.evaluation import plot_confusion_matrix\n"
            "from src.utils.io import FIGURES_DIR\n"
            "m = compute_metrics(y_test, proba_test.argmax(1), proba_test)\n"
            "FIGURES_DIR.mkdir(parents=True, exist_ok=True)\n"
            "plot_confusion_matrix(m['confusion_matrix'], CLASS_ORDER, FIGURES_DIR / 'nb_baseline_confusion.png')\n"
            "from IPython.display import Image\n"
            "Image(filename=str(FIGURES_DIR / 'nb_baseline_confusion.png'))"
        ),
        md(
            "Baseline показывает сильное качество уже на линейной модели: данные частично "
            "линейно разделимы по ключевым антителам. Главные ошибки - между клинически "
            "близкими классами (например, СКВ/Шёгрен, ПсА/РА)."
        ),
    ]


def experiments() -> list:
    return [
        md(
            "# 03. Эксперименты с алгоритмами\n\n"
            "Результаты полного прогона: RandomForest, LightGBM, XGBoost, SVM-RBF, MLP; "
            "Optuna + 5-fold CV; сравнение стратегий обработки пропусков."
        ),
        code(BOOTSTRAP),
        code(
            "from pathlib import Path\n"
            "results_path = Path('artifacts/experiments_results.csv')\n"
            "if results_path.exists():\n"
            "    results = __import__('pandas').read_csv(results_path)\n"
            "    display(results.sort_values('val_macro_f1', ascending=False).round(4))\n"
            "else:\n"
            "    print('Run `python -m src.models.train_experiments` first')"
        ),
        code(
            "from pathlib import Path\n"
            "from IPython.display import Image\n"
            "path = Path('artifacts/figures/model_comparison.png')\n"
            "Image(filename=str(path)) if path.exists() else print('missing', path)"
        ),
        md("## Сравнение стратегий обработки пропусков (LightGBM)"),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "path = Path('artifacts/imputation_comparison.json')\n"
            "if path.exists():\n"
            "    import pandas as pd\n"
            "    display(pd.DataFrame(json.loads(path.read_text())).T.round(4))\n"
            "else:\n"
            "    print('Run train_experiments first')"
        ),
        md(
            "## Гипотезы\n\n"
            "H1-H4 проверяются скриптом `src/models/hypotheses.py`; результаты сохраняются "
            "в `artifacts/hypotheses.json` (10-fold CV, Wilcoxon signed-rank, alpha=0.05)."
        ),
        code(
            "from pathlib import Path\n"
            "import json, pandas as pd\n"
            "path = Path('artifacts/hypotheses.json')\n"
            "if path.exists():\n"
            "    h = json.loads(path.read_text())['hypotheses']\n"
            "    display(pd.DataFrame({k: {'metric': v['metric'], 'baseline': v.get('baseline_mean'),\n"
            "        'variant': v.get('variant_mean'), 'diff': v.get('mean_diff'), 'p': v.get('p_value'),\n"
            "        'conclusion': v['conclusion']} for k, v in h.items()}).T)\n"
            "else:\n"
            "    print('Run python -m src.models.hypotheses first')"
        ),
        md(
            "**Вывод:** бустинговые модели (LightGBM/XGBoost) превосходят линейный baseline "
            "по macro-F1 за счёт нелинейных взаимодействий и нативной обработки пропусков; "
            "SVM/MLP проигрывают по скорости и качеству. Финальная модель - LightGBM."
        ),
    ]


def final_model() -> list:
    return [
        md(
            "# 04. Финальная модель\n\n"
            "LightGBM + нативные пропуски + температурная калибровка + cost-sensitive пороги. "
            "Все числа загружаются из `artifacts/metrics.json` (получены фактическим запуском)."
        ),
        code(BOOTSTRAP),
        code(
            "import json\n"
            "from pathlib import Path\n"
            "metrics = json.loads(Path('artifacts/metrics.json').read_text())\n"
            "final = metrics['final_model']\n"
            "print('model:', final['model'])\n"
            "print('temperature:', round(final['temperature'], 3))\n"
            "print('thresholds:', {k: round(v, 2) for k, v in final['thresholds'].items()})"
        ),
        code(
            "import pandas as pd\n"
            "rows = []\n"
            "for variant in ['argmax', 'thresholded']:\n"
            "    for split in ['val', 'test']:\n"
            "        m = final[variant][split]\n"
            "        rows.append({'decision': variant, 'split': split, 'macro_f1': m['macro_f1'],\n"
            "                     'macro_recall': m['macro_recall'], 'macro_fpr': m['macro_fpr_ovr'],\n"
            "                     'roc_auc': m['roc_auc_ovr_macro'], 'accuracy': m['accuracy']})\n"
            "pd.DataFrame(rows).round(4)"
        ),
        code(
            "pd.DataFrame({c: {'precision': v['precision'], 'recall': v['recall'], 'f1': v['f1'],\n"
            "                  'fpr': v['fpr_ovr'], 'support': v['support']}\n"
            "              for c, v in final['thresholded']['test']['per_class'].items()}).T.round(3)"
        ),
        md("## Бизнес-цели"),
        code("pd.Series(final['business_targets']).to_string()"),
        md("## Fairness (equalized odds)"),
        code(
            "for group, payload in final['fairness'].items():\n"
            "    print(group, 'max EO diff =', round(payload['max_equalized_odds_diff'], 4),\n"
            "          '| macro =', round(payload['macro_equalized_odds_diff'], 4))"
        ),
        md("## Калибровка"),
        code("final['calibration']"),
        md("## Матрица ошибок и SHAP"),
        code(
            "from pathlib import Path\n"
            "from IPython.display import Image\n"
            "for name in ['final_confusion_matrix.png', 'roc_pr_curves.png', 'calibration_curve.png']:\n"
            "    path = Path('artifacts/figures') / name\n"
            "    if path.exists():\n"
            "        display(Image(filename=str(path)))"
        ),
        code(
            "from pathlib import Path\n"
            "from IPython.display import Image\n"
            "path = Path('artifacts/figures/shap_global_importance.png')\n"
            "Image(filename=str(path)) if path.exists() else print('missing')"
        ),
        code(
            "from pathlib import Path\n"
            "from IPython.display import Image\n"
            "path = Path('artifacts/shap/beeswarm_rheumatoid_arthritis.png')\n"
            "Image(filename=str(path)) if path.exists() else print('missing')"
        ),
        md("## Анализ ошибок"),
        code(
            "import pandas as pd\n"
            "preds = pd.read_csv('artifacts/test_predictions.csv')\n"
            "errors = preds[preds['true_class'] != preds['predicted_class']]\n"
            "display(errors.groupby(['true_class', 'predicted_class']).size().sort_values(ascending=False).head(10))\n"
            "errors.head(10)"
        ),
        md(
            "## Выводы\n\n"
            "- Пороговое правило повышает recall ценой умеренного роста FPR (в пределах < 0.20).\n"
            "- Калибровка снижает ECE, что делает вероятности пригодными для клинического показа.\n"
            "- Слабейший класс - реактивный артрит (мало примеров); см. ограничения в model card."
        ),
    ]


def main() -> None:
    NB_DIR.mkdir(parents=True, exist_ok=True)
    write(NB_DIR / "01_data_preparation.ipynb", data_preparation())
    write(NB_DIR / "02_baseline_model.ipynb", baseline_model())
    write(NB_DIR / "03_model_experiments.ipynb", experiments())
    write(NB_DIR / "04_final_model.ipynb", final_model())


if __name__ == "__main__":
    main()
