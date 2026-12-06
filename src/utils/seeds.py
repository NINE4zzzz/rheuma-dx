"""Reproducibility helpers.

Every entry point calls :func:`set_seed` before touching data or models so that
splits, model fits and stochastic optimisers are reproducible.
"""
from __future__ import annotations

import os
import random

import numpy as np

SEED = 42


def set_seed(seed: int = SEED) -> None:
    """Seed Python, NumPy and the ``PYTHONHASHSEED`` environment variable."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
