# PowerShell equivalent of the Makefile for Windows hosts without `make`.
# Usage: .\make.ps1 train
param([Parameter(Position = 0)][string]$Target = "help")

$ErrorActionPreference = "Stop"
$Py = ".venv\Scripts\python.exe"
$Compose = "docker compose -f deployment/docker-compose.yml"

switch ($Target) {
    "bootstrap" {
        if (-not (Test-Path $Py)) { uv venv --python 3.11 .venv }
        uv pip install --python $Py -r requirements.txt -r requirements-dev.txt
        if (-not (Test-Path ".env")) { Copy-Item ".env.example" ".env" }
    }
    "data"      { & $Py -m src.data.load_raw }
    "up"        { Invoke-Expression "$Compose up -d postgres redis kafka kafka-init" }
    "down"      { Invoke-Expression "$Compose --profile etl --profile streaming --profile monitoring down" }
    "logs"      { Invoke-Expression "$Compose logs -f --tail 100" }
    "etl"       { & $Py -m src.etl_pipeline --init }
    "fs"        { & $Py -m src.features.materialize }
    "train"     {
        & $Py -m src.models.train_baseline
        & $Py -m src.models.train_experiments
        & $Py -m src.models.train_final
        & $Py -m src.models.hypotheses
    }
    "api"       { & $Py -m uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload }
    "test"      { & $Py -m pytest --cov=src --cov-report=term-missing --cov-report=html:artifacts/coverage }
    "stream"    { Invoke-Expression "$Compose --profile streaming up --build producer consumer" }
    "report"    { & $Py scripts/build_report.py }
    "slides"    { & $Py scripts/build_slides.py }
    "smoke"     { bash scripts/smoke_test.sh }
    default {
        Write-Host "Targets: bootstrap data up down logs etl fs train api test stream report slides smoke"
    }
}
