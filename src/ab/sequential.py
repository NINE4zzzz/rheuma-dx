"""Sequential testing utilities for the shadow A/B.

Implements a two-sided O'Brien-Fleming alpha-spending boundary and an exact
McNemar test at information fractions.  Used by :mod:`src.ab.shadow`.
"""
from __future__ import annotations

import math

from scipy.stats import binomtest, norm


def obrien_fleming_alpha(information_fraction: float, alpha: float = 0.05) -> float:
    """Cumulative two-sided alpha spent at ``t`` in (0, 1]."""
    t = min(max(float(information_fraction), 1e-9), 1.0)
    z = norm.ppf(1 - alpha / 2)
    return float(2 * (1 - norm.cdf(z / math.sqrt(t))))


def mcnemar_exact(champion_correct: int, challenger_correct: int) -> dict:
    """Exact McNemar from the two discordant counts.

    ``b`` = champion correct & challenger wrong, ``c`` = the reverse.
    """
    b = int(champion_correct)
    c = int(challenger_correct)
    if b + c == 0:
        p = 1.0
    else:
        p = float(binomtest(min(b, c), b + c, 0.5).pvalue)
    return {
        "champion_only_correct": b,
        "challenger_only_correct": c,
        "discordant_pairs": b + c,
        "p_value": p,
    }


def sequential_mcnemar(
    champion_correct: list[bool],
    challenger_correct: list[bool],
    checkpoints: tuple[float, ...] = (0.5, 1.0),
    alpha: float = 0.05,
) -> dict:
    """Interim McNemar looks at pre-specified information fractions.

    Returns one entry per checkpoint with the cumulative b/c counts, raw p-value,
    the O'Brien-Fleming boundary and a stopping decision.
    """
    n = len(champion_correct)
    if n == 0:
        return {"checkpoints": [], "stopped_at": None, "decision": "no data"}
    looks = []
    stopped_at = None
    decision = "continue"
    for fraction in checkpoints:
        cut = min(n, max(1, int(round(n * fraction))))
        a = list(champion_correct[:cut])
        b = list(challenger_correct[:cut])
        only_champion = sum(1 for x, y in zip(a, b) if x and not y)
        only_challenger = sum(1 for x, y in zip(a, b) if y and not x)
        test = mcnemar_exact(only_champion, only_challenger)
        boundary = obrien_fleming_alpha(fraction, alpha)
        p = test["p_value"]
        if stopped_at is None:
            if p < boundary and only_challenger > only_champion:
                decision = "stop_for_efficacy"
                stopped_at = fraction
            elif p < boundary and only_champion > only_challenger:
                decision = "stop_for_harm"
                stopped_at = fraction
        looks.append(
            {
                "information_fraction": fraction,
                "n": cut,
                **test,
                "alpha_spent": boundary,
                "crosses_boundary": bool(p < boundary),
            }
        )
    return {"checkpoints": looks, "stopped_at": stopped_at, "decision": decision}


def simulate_sequential(
    champion_correct: list[bool],
    challenger_correct: list[bool],
    seed: int = 42,
    checkpoints: tuple[float, ...] = (0.5, 1.0),
) -> dict:
    """Shuffle the paired outcomes once to mimic a stream, then run the looks."""
    import numpy as np

    order = np.random.default_rng(seed).permutation(len(champion_correct))
    a = [champion_correct[i] for i in order]
    b = [challenger_correct[i] for i in order]
    return sequential_mcnemar(a, b, checkpoints)
