"""Periodic drift and Kafka-lag exporter.

Writes Prometheus textfiles (plus JSON snapshots) that node_exporter's
textfile collector or a pushgateway can expose:

    python scripts/monitoring_job.py --once
    python scripts/monitoring_job.py --interval 300
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from src.monitoring.drift import compute_drift
from src.monitoring.drift import to_prometheus as drift_to_prometheus
from src.monitoring.kafka_lag import collect_lag
from src.monitoring.kafka_lag import to_prometheus as lag_to_prometheus
from src.utils.logging import get_logger

logger = get_logger(__name__)


def run_drift(reference_path: Path, current_path: Path, out_dir: Path) -> dict:
    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)
    report = compute_drift(reference, current)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "drift_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "drift.prom").write_text(drift_to_prometheus(report), encoding="utf-8")
    return report


def run_kafka(
    bootstrap: str, group: str, topic: str, dlq_topic: str | None, out_dir: Path
) -> dict:
    report = collect_lag(bootstrap, group, topic, dlq_topic)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "kafka_lag.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "kafka_lag.prom").write_text(lag_to_prometheus(report), encoding="utf-8")
    return report


def run_once(config: dict) -> dict:
    """One monitoring cycle; failures in one exporter do not stop the other."""
    out_dir = Path(config["out_dir"])
    result: dict = {"started_at": time.time(), "drift": None, "kafka": None, "errors": []}
    try:
        result["drift"] = run_drift(
            Path(config["reference"]), Path(config["current"]), out_dir
        )
    except Exception as exc:  # noqa: BLE001 - keep the loop alive
        result["errors"].append(f"drift: {exc}")
        logger.exception("drift exporter failed")
    if not config.get("skip_kafka"):
        try:
            result["kafka"] = run_kafka(
                config["bootstrap"],
                config["group"],
                config["topic"],
                config.get("dlq_topic"),
                out_dir,
            )
        except Exception as exc:  # noqa: BLE001
            result["errors"].append(f"kafka: {exc}")
            logger.exception("kafka lag exporter failed")
    result["finished_at"] = time.time()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Periodic monitoring exporter.")
    parser.add_argument("--reference", default="data/processed/train.csv")
    parser.add_argument("--current", default="data/processed/test.csv")
    parser.add_argument("--out-dir", default="artifacts/monitoring")
    parser.add_argument("--bootstrap", default="localhost:9092")
    parser.add_argument("--group", default="rheuma-consumer")
    parser.add_argument("--topic", default="lab.results.raw")
    parser.add_argument("--dlq-topic", default="lab.results.dlq")
    parser.add_argument("--skip-kafka", action="store_true")
    parser.add_argument("--interval", type=int, default=300, help="seconds between runs")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    config = vars(args)
    while True:
        result = run_once(config)
        logger.info(
            "monitoring cycle done: drift=%s kafka=%s errors=%s",
            "ok" if result["drift"] is not None else "skipped",
            "ok" if result["kafka"] is not None else "skipped",
            result["errors"],
        )
        if args.once:
            break
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
