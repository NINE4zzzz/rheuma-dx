"""Generate docs/architecture.png with matplotlib (no Graphviz dependency).

Usage::

    python scripts/build_architecture.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"

PALETTE = {
    "source": "#dbeafe",
    "ingest": "#fef3c7",
    "storage": "#dcfce7",
    "ml": "#ede9fe",
    "serving": "#fee2e2",
    "monitor": "#e5e7eb",
}
EDGE = "#334155"


def band(ax, y: float, height: float, title: str, color: str) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (1, y),
            98,
            height,
            boxstyle="round,pad=0.003,rounding_size=0.6",
            fc=color,
            ec=EDGE,
            lw=1.0,
            alpha=0.55,
        )
    )
    ax.text(2.0, y + height - 1.0, title, fontsize=10, fontweight="bold", color=EDGE, va="top")


def box(ax, x: float, y: float, w: float, h: float, text: str, color: str, fontsize=7.4) -> None:
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.002,rounding_size=0.35",
            fc="white",
            ec=EDGE,
            lw=0.9,
        )
    )
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#0f172a")


def arrow(ax, x1: float, y1: float, x2: float, y2: float) -> None:
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1),
            (x2, y2),
            arrowstyle="-|>",
            mutation_scale=11,
            color=EDGE,
            lw=1.0,
            shrinkA=1,
            shrinkB=1,
        )
    )


def build() -> Path:
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    ax.set_title(
        "rheuma-dx - system architecture (differential diagnosis of rheumatic diseases)",
        fontsize=13,
        fontweight="bold",
        pad=8,
    )

    # 1. Sources
    band(ax, 88, 9, "Data sources", PALETTE["source"])
    box(ax, 3, 89.2, 27, 5.6, "Rheumatic & Autoimmune\nDisease Dataset (Excel, 12 085 rows)", PALETTE["source"])
    box(ax, 34, 89.2, 27, 5.6, "LIS / EMR (future)\nHL7 / FHIR feed", PALETTE["source"])
    box(ax, 65, 89.2, 32, 5.6, "Public reference data\nWikipedia / MedlinePlus + CSV fallback", PALETTE["source"])

    # 2. Ingestion
    band(ax, 72, 12, "Ingestion & processing", PALETTE["ingest"])
    box(ax, 3, 73.5, 20, 7.5, "load_raw.py\nExcel -> raw.patients\n(openpyxl, SQLAlchemy)", PALETTE["ingest"])
    box(ax, 26, 73.5, 22, 7.5, "etl_pipeline.py\nidempotent ETL\nraw -> cleaned -> features -> enriched", PALETTE["ingest"])
    box(ax, 51, 73.5, 21, 7.5, "Kafka producer\nlab.result events\n(async, idempotent)", PALETTE["ingest"])
    box(ax, 75, 73.5, 22, 7.5, "Kafka consumer\nmanual commit after write\n(group.id, dedup by event_id)", PALETTE["ingest"])

    # 3. Storage
    band(ax, 55, 12, "Storage", PALETTE["storage"])
    box(ax, 3, 56.5, 30, 7.5, "PostgreSQL\nraw | cleaned | features | enriched\nfs | predictions", PALETTE["storage"])
    box(ax, 36, 56.5, 24, 7.5, "Redis\nonline feature store\n(TTL, low latency)", PALETTE["storage"])
    box(ax, 63, 56.5, 34, 7.5, "Kafka (KRaft)\nlab.results.raw | lab.results.features\npredictions | dead-letter queue", PALETTE["storage"])

    # 4. ML platform
    band(ax, 38, 12, "ML platform", PALETTE["ml"])
    box(ax, 3, 39.5, 19, 7.5, "Training\nbaseline / experiments\n/ final (LightGBM)", PALETTE["ml"])
    box(ax, 24.5, 39.5, 17, 7.5, "Hyper-parameter search\nOptuna + 5-fold CV", PALETTE["ml"])
    box(ax, 44, 39.5, 20, 7.5, "Evaluation & explainability\nmetrics, confusion, SHAP,\nfairness, calibration", PALETTE["ml"])
    box(ax, 66.5, 39.5, 30.5, 7.5, "Artefact registry\nmodel.joblib + sha256 | metrics.json\nrequirements-lock.txt | hypothesis log", PALETTE["ml"])

    # 5. Serving
    band(ax, 21, 12, "Serving", PALETTE["serving"])
    box(ax, 3, 22.5, 30, 7.5, "FastAPI\nPOST /predict | /predict/batch\nGET /health | /model/info", PALETTE["serving"])
    box(ax, 36, 22.5, 27, 7.5, "Model loader\nhash verification, temperature,\nthresholded top-3 + SHAP", PALETTE["serving"])
    box(ax, 66, 22.5, 31, 7.5, "Feature endpoint\nGET /features/{id}\nonline Redis -> offline PIT", PALETTE["serving"])

    # 6. Monitoring & consumers
    band(ax, 4, 12, "Monitoring, governance & consumers", PALETTE["monitor"])
    box(ax, 3, 5.5, 18, 7.5, "Prometheus\nrequest / latency /\nprediction metrics", PALETTE["monitor"])
    box(ax, 23.5, 5.5, 18, 7.5, "Grafana dashboards\n(future) + alerts\non drift / latency", PALETTE["monitor"])
    box(ax, 44, 5.5, 18, 7.5, "A/B shadow mode\nchampion LogReg vs\nchallenger LightGBM", PALETTE["monitor"])
    box(ax, 64.5, 5.5, 15, 7.5, "Rheumatologist UI\ntop-3 + explanations", PALETTE["monitor"])
    box(ax, 82, 5.5, 15, 7.5, "QA / audit\nmodel card, fairness,\ndata lineage", PALETTE["monitor"])

    # Cross-band arrows
    for x in (15, 37, 60, 85):
        arrow(ax, x, 88, x, 85)
    for x in (15, 37, 60, 85):
        arrow(ax, x, 72, x, 69)
    for x in (15, 45, 70):
        arrow(ax, x, 55, x, 52)
    for x in (15, 50, 82):
        arrow(ax, x, 38, x, 35)
    for x in (15, 45, 80):
        arrow(ax, x, 21, x, 18)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT, dpi=180)
    plt.close(fig)
    return OUT


if __name__ == "__main__":
    print(f"Saved {build()}")
