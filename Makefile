ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python.exe
BASH := bash
else
PY := .venv/bin/python
BASH := bash
endif

COMPOSE := docker compose -f deployment/docker-compose.yml
DATA := data/raw/Rheumatic and Autoimmune Disease Dataset.xlsx

.PHONY: bootstrap data up down logs etl fs train api test stream report slides smoke lint clean monitor ab shadow migrate manifest release trust profiles

bootstrap: ## Create the venv and install dependencies
	uv venv --python 3.11 .venv || python -m venv .venv
	uv pip install --python $(PY) -r requirements.txt -r requirements-dev.txt
	cp -n .env.example .env || true

data: ## Load the Excel workbook into raw.patients
	$(PY) -m src.data.load_raw

up: ## Start Postgres, Redis and Kafka (KRaft)
	$(COMPOSE) up -d postgres redis kafka kafka-init

down: ## Stop all containers
	$(COMPOSE) --profile etl --profile streaming --profile monitoring --profile schema down

logs:
	$(COMPOSE) logs -f --tail 100

etl: ## raw -> cleaned -> features -> enriched (idempotent)
	$(PY) -m src.etl_pipeline --init

fs: ## Materialise features into Redis
	$(PY) -m src.features.materialize

train: ## Baseline + experiments + final model
	$(PY) -m src.models.train_baseline
	$(PY) -m src.models.train_experiments
	$(PY) -m src.models.train_final
	$(PY) -m src.models.hypotheses

api: ## Run the FastAPI service locally
	$(PY) -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload

test: ## Unit + integration tests with coverage
	$(PY) -m pytest --cov=src --cov-report=term-missing --cov-report=html:artifacts/coverage

stream: ## Producer + consumer (streaming profile)
	$(COMPOSE) --profile streaming up --build producer consumer

report: ## Build docs/report.pdf
	$(PY) scripts/build_report.py

slides: ## Build docs/presentation.pptx and docs/presentation.pdf
	$(PY) scripts/build_slides.py

smoke: ## End-to-end smoke test against a running API
	$(BASH) scripts/smoke_test.sh

lint:
	$(PY) -m ruff check src tests scripts

monitor: ## One drift + Kafka-lag export cycle
	$(PY) scripts/monitoring_job.py --once

ab: ## Offline A/B analysis
	$(PY) -m src.models.ab_test

shadow: ## Shadow A/B simulation on the test split
	$(PY) -m src.ab.shadow --simulate

migrate: ## Apply pending SQL migrations
	$(PY) -m src.db.migrate --apply

manifest: ## Hash key artefacts
	$(PY) scripts/build_manifest.py

release: ## Build the GitHub Release bundle
	$(PY) scripts/package_release.py

trust: ## Circularity/robustness audit
	$(PY) -m src.models.trust_audit

profiles: ## AS threshold Pareto profiles
	$(PY) -m src.models.threshold_profiles

clean:
	rm -rf .pytest_cache .ruff_cache .mypy_cache htmlcov .coverage
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
