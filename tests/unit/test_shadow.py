"""Tests for the shadow A/B harness and sequential boundaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from src.ab.sequential import (
    mcnemar_exact,
    obrien_fleming_alpha,
    sequential_mcnemar,
)
from src.ab.shadow import analyze_pairs, render_markdown
from src.data.preprocessing import CLASS_ORDER


def test_obrien_fleming_alpha_is_monotonic_and_capped() -> None:
    first = obrien_fleming_alpha(0.5)
    last = obrien_fleming_alpha(1.0)
    assert first < last
    assert last == pytest.approx(0.05)
    assert obrien_fleming_alpha(1.5) == last


def test_mcnemar_exact_matches_binomial() -> None:
    result = mcnemar_exact(5, 15)
    assert result["champion_only_correct"] == 5
    assert result["challenger_only_correct"] == 15
    assert result["p_value"] == binomtest(5, 20, 0.5).pvalue


def test_sequential_stops_for_efficacy_when_challenger_clearly_better() -> None:
    champion = [False] * 40 + [True] * 60
    challenger = [True] * 100
    result = sequential_mcnemar(champion, challenger, checkpoints=(0.5, 1.0))
    assert result["decision"] == "stop_for_efficacy"
    assert result["stopped_at"] == 0.5
    assert result["checkpoints"][0]["crosses_boundary"] is True


def test_sequential_continue_without_difference() -> None:
    champion = [True, False] * 50
    challenger = [True, False] * 50
    result = sequential_mcnemar(champion, challenger)
    assert result["decision"] == "continue"
    assert result["stopped_at"] is None


def _pairs(n: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    true = [CLASS_ORDER[i % 3] for i in range(n)]
    champion = [value if rng.random() < 0.6 else CLASS_ORDER[0] for value in true]
    challenger = [value if rng.random() < 0.8 else CLASS_ORDER[0] for value in true]
    return pd.DataFrame(
        {
            "true_class": true,
            "champion_class": champion,
            "challenger_class": challenger,
            "champion_top3": [[value, CLASS_ORDER[0], CLASS_ORDER[1]] for value in champion],
            "challenger_top3": [[value, CLASS_ORDER[0], CLASS_ORDER[1]] for value in challenger],
        }
    )


def test_analyze_pairs_reports_paired_statistics() -> None:
    result = analyze_pairs(_pairs())
    assert result["n"] == 30
    assert 0 <= result["champion"]["macro_recall"] <= 1
    assert 0 <= result["challenger"]["macro_recall"] <= 1
    assert "p_value" in result["mcnemar_top1"]
    assert "checkpoints" in result["sequential_top1"]


def test_analyze_pairs_handles_empty_frame() -> None:
    result = analyze_pairs(pd.DataFrame())
    assert result["n"] == 0
    assert "error" in result


def test_render_markdown_contains_core_sections() -> None:
    markdown = render_markdown(
        {"generated_at": "2026-01-01T00:00:00", "analysis": analyze_pairs(_pairs())}
    )
    assert "# Shadow A/B simulation" in markdown
    assert "McNemar" in markdown
    assert "O'Brien" in markdown
