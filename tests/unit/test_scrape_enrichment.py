"""Unit tests for the optional web-scraping enrichment."""
from __future__ import annotations

import pandas as pd

from src import etl_pipeline
from src.data import scrape_enrichment as se


def _reference_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "antibody": ["ANA", "RF"],
            "disease": ["SLE", "RA"],
            "reference_range": ["negative", "< 14"],
            "clinical_note": ["curated", "curated"],
            "source": ["Curated", "Curated"],
        }
    )


def test_extract_summary_returns_first_substantial_paragraph() -> None:
    page = "<html><p>short</p><p>" + "long paragraph " * 20 + "</p></html>"
    summary = se.extract_summary(page, max_chars=80)
    assert summary is not None
    assert summary.startswith("long paragraph")
    assert len(summary) == 80


def test_extract_summary_returns_none_without_content() -> None:
    assert se.extract_summary("<html><p>tiny</p></html>") is None
    assert se.extract_summary("not html at all") is None


def test_enrich_merges_scraped_rows_and_keeps_fallback(monkeypatch, tmp_path) -> None:
    fallback = tmp_path / "fallback.csv"
    enriched = tmp_path / "enriched.csv"
    _reference_frame().to_csv(fallback, index=False)

    monkeypatch.setattr(se, "FALLBACK_CSV", fallback)
    monkeypatch.setattr(se, "ENRICHED_CSV", enriched)
    monkeypatch.setattr(se, "SOURCE_URLS", {"ANA": "https://example.org/ana"})
    monkeypatch.setattr(
        se, "fetch_page", lambda url: "<html><p>" + "scraped note " * 20 + "</p></html>"
    )

    result = se.enrich()

    assert result.loc[result["antibody"] == "ANA", "source"].iloc[0] == "Wikipedia (scraped)"
    assert "https://example.org/ana" in result.loc[result["antibody"] == "ANA", "clinical_note"].iloc[0]
    assert result.loc[result["antibody"] == "RF", "source"].iloc[0] == "Curated"
    assert enriched.exists()
    assert len(pd.read_csv(enriched)) == 2


def test_build_enriched_auto_prefers_scraped_file(monkeypatch, tmp_path) -> None:
    _reference_frame().to_csv(tmp_path / "antibody_associations.csv", index=False)
    scraped = _reference_frame()
    scraped["source"] = "Wikipedia (scraped)"
    scraped.to_csv(tmp_path / "antibody_associations_enriched.csv", index=False)

    captured: dict = {}
    monkeypatch.setattr(etl_pipeline, "REFERENCE_DIR", tmp_path)
    monkeypatch.setattr(
        etl_pipeline,
        "write_layer",
        lambda df, table, engine: captured.update(df=df, table=table) or len(df),
    )

    n_rows = etl_pipeline.build_enriched(object(), source="auto")

    assert n_rows == 2
    assert set(captured["df"]["source"]) == {"Wikipedia (scraped)"}
    assert captured["table"] == "enriched.antibody_reference"


def test_build_enriched_fallback_uses_curated_file(monkeypatch, tmp_path) -> None:
    _reference_frame().to_csv(tmp_path / "antibody_associations.csv", index=False)
    scraped = _reference_frame()
    scraped["source"] = "Wikipedia (scraped)"
    scraped.to_csv(tmp_path / "antibody_associations_enriched.csv", index=False)

    captured: dict = {}
    monkeypatch.setattr(etl_pipeline, "REFERENCE_DIR", tmp_path)
    monkeypatch.setattr(
        etl_pipeline,
        "write_layer",
        lambda df, table, engine: captured.update(df=df) or len(df),
    )

    etl_pipeline.build_enriched(object(), source="fallback")

    assert set(captured["df"]["source"]) == {"Curated"}
