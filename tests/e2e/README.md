# E2E tests

`test_ui.py` is an optional Playwright test for the web interface.

```powershell
.venv\Scripts\pip.exe install playwright
.venv\Scripts\playwright.exe install chromium
# with the API running on http://127.0.0.1:8000
$env:RUN_E2E='1'
.venv\Scripts\python.exe -m pytest tests\e2e\test_ui.py
```

Without Playwright or `RUN_E2E=1` the test is skipped, so the normal suite stays
fast and dependency-free.
