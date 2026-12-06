"""Generate Markdown tables from artifacts/metrics.json for the report and slides.

Usage::

    python scripts/build_metrics_tables.py

Writes one .md file per table into artifacts/tables/ so documents can quote
numbers without manual transcription errors.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = ROOT / "artifacts" / "metrics.json"
OUT = ROOT / "artifacts" / "tables"


def write(name: str, frame: pd.DataFrame, index: bool = False) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.md"
    path.write_text(frame.to_markdown(index=index), encoding="utf-8")
    print(f"wrote {path}")


def main() -> None:
    import json

    if not METRICS.exists():
        raise SystemExit(f"Missing {METRICS}; run the training pipeline first.")
    metrics = json.loads(METRICS.read_text(encoding="utf-8"))

    if "baseline_logreg" in metrics:
        base = metrics["baseline_logreg"]
        rows = [
            {"split": split, **{k: base[split][k] for k in
              ("macro_f1", "macro_recall", "macro_fpr_ovr", "roc_auc_ovr_macro", "accuracy")}}
            for split in ("val", "test")
        ]
        write("baseline_summary", pd.DataFrame(rows).round(4))

    if "experiments" in metrics:
        exp = pd.DataFrame(metrics["experiments"]["results"])
        cols = ["model", "cv_macro_f1", "val_macro_f1", "val_macro_recall",
                "val_macro_fpr", "val_roc_auc", "val_pr_auc", "latency_p95_ms"]
        write("experiments_comparison", exp[cols].sort_values("val_macro_f1", ascending=False).round(4))
        imp = metrics["experiments"].get("imputation_comparison", {})
        if imp:
            write("imputation_comparison", pd.DataFrame(imp).T.round(4), index=True)

    if "final_model" in metrics:
        final = metrics["final_model"]
        rows = []
        for decision in ("argmax", "thresholded"):
            for split in ("val", "test"):
                m = final[decision][split]
                rows.append({
                    "decision": decision, "split": split,
                    "macro_f1": m["macro_f1"], "macro_recall": m["macro_recall"],
                    "macro_fpr": m["macro_fpr_ovr"], "roc_auc": m["roc_auc_ovr_macro"],
                    "pr_auc": m["pr_auc_macro"], "accuracy": m["accuracy"],
                })
        write("final_summary", pd.DataFrame(rows).round(4))

        per_class = pd.DataFrame(final["thresholded"]["test"]["per_class"]).T
        per_class = per_class[["precision", "recall", "f1", "fpr_ovr", "support"]]
        write("final_per_class", per_class.round(4), index=True)

        fairness = []
        for group in ("sex", "age_group"):
            payload = final["fairness"][group]
            fairness.append({
                "attribute": group,
                "max_equalized_odds_diff": round(payload["max_equalized_odds_diff"], 4),
                "macro_equalized_odds_diff": round(payload["macro_equalized_odds_diff"], 4),
            })
        write("fairness_summary", pd.DataFrame(fairness))

        write("business_targets", pd.Series(final["business_targets"], name="value").to_frame().astype(str))

        thresholds = pd.Series(final["thresholds"], name="threshold").sort_values()
        write("thresholds", thresholds.to_frame().round(3), index=True)

    if "hypotheses" in metrics:
        hyp = metrics["hypotheses"]["hypotheses"]
        rows = []
        for name, payload in hyp.items():
            rows.append({
                "hypothesis": name,
                "metric": payload["metric"],
                "baseline": payload.get("baseline_mean", payload.get("best_single_auc")),
                "variant": payload.get("variant_mean", payload.get("auc_interaction")),
                "diff": payload.get("mean_diff"),
                "p_value": payload.get("p_value"),
                "conclusion": payload["conclusion"],
            })
        write("hypotheses", pd.DataFrame(rows))


if __name__ == "__main__":
    main()
