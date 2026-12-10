"""Deterministic property-style tests for raw -> feature conversion."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd

from src.data.preprocessing import (
    EXTENDED_FEATURES,
    add_derived_features,
    add_interaction_features,
)
from src.models.predict import raw_patient_to_frame


def _patient(rng: random.Random) -> dict:
    def maybe(value, p=0.8):
        return value if rng.random() < p else None

    return {
        "age": rng.randint(18, 100),
        "gender": rng.choice(["Male", "Female"]),
        "esr": maybe(rng.uniform(0, 150)),
        "crp": maybe(rng.uniform(0, 400)),
        "rf": maybe(rng.uniform(0, 1000)),
        "anti_ccp": maybe(rng.uniform(0, 1000)),
        "hla_b27": maybe(rng.choice(["Positive", "Negative"])),
        "ana": maybe(rng.choice(["Positive", "Negative"])),
        "anti_ro": maybe(rng.choice(["Positive", "Negative"])),
        "anti_la": maybe(rng.choice(["Positive", "Negative"])),
        "anti_dsdna": maybe(rng.choice(["Positive", "Negative"])),
        "anti_sm": maybe(rng.choice(["Positive", "Negative"])),
        "c3": maybe(rng.uniform(10, 300)),
        "c4": maybe(rng.uniform(1, 100)),
    }


def test_raw_patient_to_frame_is_always_well_formed() -> None:
    rng = random.Random(0)
    for _ in range(60):
        frame = raw_patient_to_frame(_patient(rng))
        assert list(frame.columns) == EXTENDED_FEATURES
        assert len(frame) == 1
        numeric = frame.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        assert not np.isinf(numeric).any()
        binary = frame[["hla_b27", "ana", "anti_ro", "anti_la", "anti_dsdna", "anti_sm"]].to_numpy()
        assert set(np.unique(binary[~np.isnan(binary)])) <= {0.0, 1.0}


def test_age_group_boundaries() -> None:
    expected = {18: 0, 39: 0, 40: 1, 64: 1, 65: 2, 100: 2}
    for age, group in expected.items():
        frame = raw_patient_to_frame({"age": age, "gender": "Female"})
        assert frame["age_group"].iloc[0] == group


def test_derived_and_interaction_features_are_idempotent() -> None:
    frame = raw_patient_to_frame(_patient(random.Random(7)))
    once = add_interaction_features(add_derived_features(frame))
    twice = add_interaction_features(add_derived_features(once))
    pd.testing.assert_frame_equal(once, twice)
