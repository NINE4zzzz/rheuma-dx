"""Materialise offline features into the online Redis store.

Usage::

    python -m src.features.materialize            # all entities
    python -m src.features.materialize --limit 500
"""
from __future__ import annotations

import argparse
import os

import redis
from dotenv import load_dotenv
from sqlalchemy import text

from src.data.load_raw import get_engine
from src.features.feature_store import FeatureStore
from src.utils.logging import get_logger

logger = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialise features into Redis")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ttl", type=int, default=3600)
    args = parser.parse_args()

    load_dotenv()
    engine = get_engine()
    client = redis.Redis.from_url(os.getenv("REDIS_URL", "redis://localhost:6379/0"))
    store = FeatureStore(engine, client, ttl=args.ttl)

    ids = None
    if args.limit:
        with engine.connect() as conn:
            ids = [
                row[0]
                for row in conn.execute(
                    text("SELECT entity_id FROM fs.patient_features LIMIT :n"), {"n": args.limit}
                )
            ]
    n = store.materialize(ids, ttl=args.ttl)
    logger.info("Materialised %d features into Redis", n)


if __name__ == "__main__":
    main()
