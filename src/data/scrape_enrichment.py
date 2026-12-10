"""Optional web-scraping enrichment of antibody reference data.

Fetches the introductory paragraph of a public Wikipedia page for each
antibody, respecting ``robots.txt``, with an on-disk cache and a guaranteed
fallback to the curated local CSV (``data/reference/antibody_associations.csv``).

Usage::

    python -m src.data.scrape_enrichment
"""
from __future__ import annotations

import hashlib
import time
import urllib.robotparser
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd
from lxml import html as lxml_html

from src.utils.io import REFERENCE_DIR
from src.utils.logging import get_logger

logger = get_logger(__name__)

SOURCE_URLS = {
    "ANA": "https://en.wikipedia.org/wiki/Antinuclear_antibody",
    "Anti-dsDNA": "https://en.wikipedia.org/wiki/Anti-dsDNA_antibodies",
    "Anti-Sm": "https://en.wikipedia.org/wiki/Anti-Sm_antibody",
    "Anti-Ro": "https://en.wikipedia.org/wiki/Anti-SSA/Ro_autoantibodies",
    "Anti-La": "https://en.wikipedia.org/wiki/Sj%C3%B6gren_syndrome_antigen_B",
    "Anti-CCP": "https://en.wikipedia.org/wiki/Anti-citrullinated_protein_antibodies",
    "RF": "https://en.wikipedia.org/wiki/Rheumatoid_factor",
    "HLA-B27": "https://en.wikipedia.org/wiki/HLA-B27",
    "CRP": "https://en.wikipedia.org/wiki/C-reactive_protein",
    "ESR": "https://en.wikipedia.org/wiki/Erythrocyte_sedimentation_rate",
    "C3": "https://en.wikipedia.org/wiki/Complement_component_3",
    "C4": "https://en.wikipedia.org/wiki/Complement_component_4",
}
USER_AGENT = "rheuma-dx/1.0 (educational project; contact: local)"
TIMEOUT = 10
CACHE_DIR = REFERENCE_DIR / "cache"
FALLBACK_CSV = REFERENCE_DIR / "antibody_associations.csv"
ENRICHED_CSV = REFERENCE_DIR / "antibody_associations_enriched.csv"


def robots_allowed(url: str) -> bool:
    """Check ``robots.txt`` for the target URL (False on any failure)."""
    parts = urlparse(url)
    robots_url = f"{parts.scheme}://{parts.netloc}/robots.txt"
    parser = urllib.robotparser.RobotFileParser()
    try:
        request = Request(robots_url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 - fixed public hosts
            parser.parse(response.read().decode("utf-8", "ignore").splitlines())
        return parser.can_fetch(USER_AGENT, url)
    except Exception as exc:  # noqa: BLE001 - network is optional
        logger.warning("robots.txt check failed for %s: %s", url, exc)
        return False


def fetch_page(url: str) -> str | None:
    """Download a page (cached by URL hash) or return ``None`` on failure."""
    if not robots_allowed(url):
        logger.info("robots.txt disallows %s - using fallback", url)
        return None
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_file = CACHE_DIR / f"{hashlib.sha256(url.encode()).hexdigest()[:16]}.html"
    if cache_file.exists():
        return cache_file.read_text(encoding="utf-8", errors="ignore")
    try:
        request = Request(url, headers={"User-Agent": USER_AGENT})
        with urlopen(request, timeout=TIMEOUT) as response:  # noqa: S310 - fixed public hosts
            body = response.read().decode("utf-8", "ignore")
        cache_file.write_text(body, encoding="utf-8")
        time.sleep(0.5)  # be polite between requests
        return body
    except Exception as exc:  # noqa: BLE001 - network is optional
        logger.warning("fetch failed for %s: %s", url, exc)
        return None


def extract_summary(page: str, max_chars: int = 400) -> str | None:
    """Return the first substantial paragraph of an HTML page."""
    try:
        tree = lxml_html.fromstring(page)
    except Exception:  # noqa: BLE001
        return None
    for paragraph in tree.xpath("//p"):
        text = " ".join(paragraph.text_content().split())
        if len(text) > 80:
            return text[:max_chars]
    return None


def enrich() -> pd.DataFrame:
    """Merge scraped summaries into the curated associations (fallback-safe)."""
    fallback = pd.read_csv(FALLBACK_CSV, encoding="utf-8")
    rows = []
    scraped = 0
    for _, row in fallback.iterrows():
        record = row.to_dict()
        url = SOURCE_URLS.get(str(row["antibody"]))
        if url:
            page = fetch_page(url)
            summary = extract_summary(page) if page else None
            if summary:
                record["clinical_note"] = f"{summary} [{url}]"
                record["source"] = "Wikipedia (scraped)"
                scraped += 1
        rows.append(record)
    out = pd.DataFrame(rows)
    out.to_csv(ENRICHED_CSV, index=False, encoding="utf-8")
    logger.info("Enriched %d/%d antibody rows (fallback for the rest)", scraped, len(out))
    return out


if __name__ == "__main__":
    enrich()
