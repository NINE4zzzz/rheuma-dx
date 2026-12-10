"""Concurrent load test for the prediction API.

Usage::

    python scripts/load_test.py --requests 100 --concurrency 10
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx
import numpy as np


async def _one(client: httpx.AsyncClient, url: str, payload: dict, semaphore: asyncio.Semaphore):
    async with semaphore:
        start = time.perf_counter()
        try:
            response = await client.post(url, json=payload)
            ok = response.status_code == 200
        except httpx.HTTPError:
            ok = False
        return (time.perf_counter() - start) * 1000, ok


async def run(url: str, payload: dict, requests: int, concurrency: int) -> dict:
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=30.0) as client:
        start = time.perf_counter()
        results = await asyncio.gather(
            *[_one(client, url, payload, semaphore) for _ in range(requests)]
        )
        elapsed = time.perf_counter() - start
    latencies = np.array([latency for latency, _ in results])
    successes = sum(1 for _, ok in results if ok)
    return {
        "requests": requests,
        "concurrency": concurrency,
        "successes": successes,
        "error_rate": 1 - successes / requests,
        "throughput_rps": requests / elapsed,
        "latency_ms": {
            "mean": float(latencies.mean()),
            "p50": float(np.percentile(latencies, 50)),
            "p95": float(np.percentile(latencies, 95)),
            "p99": float(np.percentile(latencies, 99)),
            "max": float(latencies.max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="API load test.")
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--requests", type=int, default=50)
    parser.add_argument("--concurrency", type=int, default=5)
    parser.add_argument("--patient-file", type=Path, default=Path("data/samples/patient_example.json"))
    args = parser.parse_args()
    payload = json.loads(args.patient_file.read_text(encoding="utf-8"))
    result = asyncio.run(run(args.url, payload, args.requests, args.concurrency))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
