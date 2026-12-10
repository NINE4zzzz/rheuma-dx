"""Kafka consumer lag and dead-letter queue depth exporter.

Usage::

    python -m src.monitoring.kafka_lag --group rheuma-dx-consumer \
        --topic lab.results.raw --dlq-topic lab.results.dlq
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from kafka import KafkaConsumer, TopicPartition


def collect_lag(
    bootstrap_servers: str,
    group_id: str,
    topic: str,
    dlq_topic: str | None = None,
) -> dict:
    """Return per-partition lag for a consumer group and the DLQ end offsets."""
    consumer = KafkaConsumer(
        bootstrap_servers=bootstrap_servers,
        group_id=group_id,
        enable_auto_commit=False,
        consumer_timeout_ms=2000,
    )
    try:
        partitions = consumer.partitions_for_topic(topic) or set()
        topic_partitions = [TopicPartition(topic, p) for p in sorted(partitions)]
        end_offsets = consumer.end_offsets(topic_partitions) if topic_partitions else {}
        rows = []
        for tp in topic_partitions:
            committed = consumer.committed(tp)
            committed = 0 if committed is None else int(committed)
            end = int(end_offsets.get(tp, 0))
            rows.append(
                {
                    "topic": topic,
                    "partition": tp.partition,
                    "committed_offset": committed,
                    "end_offset": end,
                    "lag": max(end - committed, 0),
                }
            )
        dlq_depth = 0
        if dlq_topic:
            dlq_partitions = consumer.partitions_for_topic(dlq_topic) or set()
            dlq_tps = [TopicPartition(dlq_topic, p) for p in sorted(dlq_partitions)]
            if dlq_tps:
                dlq_depth = int(sum(consumer.end_offsets(dlq_tps).values()))
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "group_id": group_id,
            "partitions": rows,
            "total_lag": int(sum(row["lag"] for row in rows)),
            "dlq_topic": dlq_topic,
            "dlq_depth": dlq_depth,
        }
    finally:
        consumer.close()


def to_prometheus(report: dict) -> str:
    lines = [
        "# HELP rheuma_kafka_consumer_lag Consumer lag per partition",
        "# TYPE rheuma_kafka_consumer_lag gauge",
    ]
    for row in report["partitions"]:
        lines.append(
            f'rheuma_kafka_consumer_lag{{topic="{row["topic"]}",partition="{row["partition"]}"}} {row["lag"]}'
        )
    lines += [
        "# HELP rheuma_kafka_consumer_lag_total Total consumer lag",
        "# TYPE rheuma_kafka_consumer_lag_total gauge",
        f"rheuma_kafka_consumer_lag_total {report['total_lag']}",
        "# HELP rheuma_kafka_dlq_depth Dead-letter topic end offset",
        "# TYPE rheuma_kafka_dlq_depth gauge",
        f"rheuma_kafka_dlq_depth {report['dlq_depth']}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Kafka lag exporter.")
    parser.add_argument("--bootstrap-servers", default=os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092"))
    parser.add_argument("--group", default="rheuma-dx-consumer")
    parser.add_argument("--topic", default="lab.results.raw")
    parser.add_argument("--dlq-topic", default="lab.results.dlq")
    parser.add_argument("--output", type=Path, default=Path("artifacts/kafka_lag.json"))
    parser.add_argument("--prometheus-textfile", type=Path, default=None)
    args = parser.parse_args()

    report = collect_lag(args.bootstrap_servers, args.group, args.topic, args.dlq_topic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.prometheus_textfile:
        args.prometheus_textfile.parent.mkdir(parents=True, exist_ok=True)
        args.prometheus_textfile.write_text(to_prometheus(report), encoding="utf-8")
    print(json.dumps({"total_lag": report["total_lag"], "dlq_depth": report["dlq_depth"]}, indent=2))


if __name__ == "__main__":
    main()
