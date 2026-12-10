"""Shadow A/B persistence against the real Postgres."""
from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text

from src.ab.shadow import ShadowLogger
from src.data.load_raw import get_engine

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION") != "1",
    reason="set RUN_INTEGRATION=1 with Postgres running",
)


def _pair(event_id: str) -> dict:
    return {
        "event_id": event_id,
        "patient_id": "TEST-SHADOW",
        "champion_class": "control",
        "challenger_class": "rheumatoid_arthritis",
        "champion_top3": ["control", "reactive_arthritis", "psoriatic_arthritis"],
        "challenger_top3": ["rheumatoid_arthritis", "control", "psoriatic_arthritis"],
        "champion_probability": 0.5,
        "challenger_probability": 0.6,
        "champion_urgent": False,
        "challenger_urgent": True,
        "true_class": None,
        "metadata": {"test": True},
    }


def test_shadow_logger_roundtrip_and_idempotency() -> None:
    engine = get_engine()
    logger = ShadowLogger(engine)
    logger.ensure_schema()
    event_id = f"test-shadow-{uuid.uuid4().hex[:10]}"
    try:
        logger.log_pair(_pair(event_id))
        logger.record_outcome(event_id, "control")
        # Replaying the same event must not duplicate it or lose the outcome.
        updated = _pair(event_id)
        updated["challenger_class"] = "ankylosing_spondylitis"
        logger.log_pair(updated)

        frame = logger.load_pairs(only_labeled=True)
        rows = frame[frame["event_id"] == event_id]
        assert len(rows) == 1
        assert rows.iloc[0]["true_class"] == "control"
        assert rows.iloc[0]["challenger_class"] == "ankylosing_spondylitis"
    finally:
        with engine.begin() as conn:
            conn.execute(
                text("DELETE FROM shadow.prediction_pairs WHERE event_id = :e"), {"e": event_id}
            )
