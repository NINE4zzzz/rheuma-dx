"""Optional Playwright end-to-end test for the web interface.

Run only when Playwright and a live API are available:

    pip install playwright && playwright install chromium
    $env:RUN_E2E='1'; $env:RHEUMA_E2E_URL='http://127.0.0.1:8000'
    pytest tests/e2e/test_ui.py
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest

pytest.importorskip("playwright.sync_api")
pytestmark = pytest.mark.skipif(os.getenv("RUN_E2E") != "1", reason="set RUN_E2E=1 with a live API")


def test_language_switch_and_prediction() -> None:
    from playwright.sync_api import sync_playwright

    url = os.getenv("RHEUMA_E2E_URL", "http://127.0.0.1:8000")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page_errors = []
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        page.goto(url)
        page.click('[data-lang="ru"]')
        assert "Дифференциальная диагностика" in page.inner_text("h1")
        page.click('[data-example="ra"]')
        page.click("#predictBtn")
        page.wait_for_selector("#resultBody:not([hidden])", timeout=15000)
        assert page.inner_text("#primaryName").strip()
        assert page.inner_text("#primaryProbability").strip()
        assert page.is_visible("#downloadReport")
        with page.expect_download() as fhir_info:
            page.click("#exportFhir")
        fhir_path = fhir_info.value.path()
        content = Path(fhir_path).read_text(encoding="utf-8")
        assert "DiagnosticReport" in content
        assert "Bundle" in content

        with page.expect_download() as pdf_info:
            page.click("#downloadReport")
        pdf_bytes = Path(pdf_info.value.path()).read_bytes()
        assert pdf_bytes.startswith(b"%PDF")

        page.click('button[type="reset"]')
        page.set_input_files("#fhirFile", str(fhir_path))
        page.wait_for_function("document.querySelector('#f_age').value === '52'", timeout=5000)
        assert page.input_value("#f_age") == "52"
        assert page.input_value("#f_gender") == "Female"

        page.click('[data-lang="en"]')
        assert "differential diagnosis" in page.inner_text("h1").lower()
        assert page_errors == []
        browser.close()


def test_batch_csv_upload(tmp_path) -> None:
    from playwright.sync_api import sync_playwright

    csv_path = tmp_path / "batch.csv"
    csv_path.write_text(
        "age,gender,esr,crp,rf,anti_ccp,hla_b27,ana,anti_ro,anti_la,anti_dsdna,anti_sm,c3,c4\n"
        "52,Female,42,18.5,32,30,Negative,Positive,Negative,Negative,Negative,Negative,110,28\n"
        "34,Female,45,12,8,2,Negative,Positive,Positive,Positive,Positive,Positive,62,9\n",
        encoding="utf-8",
    )
    url = os.getenv("RHEUMA_E2E_URL", "http://127.0.0.1:8000")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page_errors = []
        page.on("pageerror", lambda exc: page_errors.append(str(exc)))
        page.goto(url)
        page.set_input_files("#batchFile", str(csv_path))
        page.wait_for_selector("#batchPreviewWrap:not([hidden])", timeout=10000)
        page.click("#batchRun")
        page.wait_for_selector("#batchResults table", timeout=20000)
        assert page.locator("#batchResults tbody tr").count() == 2
        assert page.is_visible("#batchExportJson")
        assert page.is_visible("#batchExportCsv")
        assert page_errors == []
        browser.close()


def test_accessibility_has_no_serious_violations() -> None:
    from playwright.sync_api import sync_playwright

    axe_path = Path(__file__).parent / "assets" / "axe.min.js"
    if not axe_path.exists():
        import pytest

        pytest.skip("axe-core asset is missing")
    url = os.getenv("RHEUMA_E2E_URL", "http://127.0.0.1:8000")
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        page = browser.new_page()
        page.goto(url)
        page.wait_for_selector("#patientForm")
        page.route(
            "**/static/axe-test.js",
            lambda route: route.fulfill(path=str(axe_path), content_type="application/javascript"),
        )
        page.add_script_tag(url="/static/axe-test.js")
        result = page.evaluate(
            "async () => await axe.run(document, {runOnly: {type: 'tag', "
            "values: ['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']}})"
        )
        serious = [
            violation for violation in result["violations"]
            if violation["impact"] in ("serious", "critical")
        ]
        assert not serious, [
            (item["id"], item["impact"], item["help"]) for item in serious
        ]
        browser.close()
