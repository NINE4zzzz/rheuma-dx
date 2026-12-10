# Управление артефактами

## Схема

| Тип артефакта | Где хранится | Версионирование |
|---|---|---|
| Код | Git | коммиты |
| Сырые данные | локально (`data/raw`), не коммитятся | SHA-256 в метаданных модели |
| Обработанные данные | `data/processed`, не коммитятся | генерируются ETL, seed 42 |
| Модель | `artifacts/model.joblib` (1.7 МБ) + GitHub Release | версия в `metadata.version`, SHA-256 |
| Метрики и отчёты | `artifacts/*.json`, `docs/*.md` | коммитятся |
| Окружение | `requirements-lock.txt` | lock-файл |
| Контейнеры | Docker-образы | digest (`image@sha256:...`) |

Модель небольшая, поэтому её можно хранить в Git. Для более крупных моделей используйте GitHub Releases или Git LFS.

## Окружение Python

- `uv.lock` — универсальный lock проекта (runtime + dev extra), созданный `uv lock`.
- `uv sync --extra dev` разворачивает окружение из него.
- `requirements.txt`, `requirements-dev.txt` и `requirements-lock.txt` сохранены для Docker/pip-совместимости.

## Манифест и release-bundle

```powershell
python scripts/build_manifest.py    # artifacts/manifest.json с SHA-256
python scripts/package_release.py   # dist/rheuma-dx-release.zip
```

В bundle попадают модель, sha256, метрики, A/B, rare-class experiment, lock-файл, отчёт, презентация и `RELEASE_NOTES.md`. Публикация:

```powershell
gh release create v1.2.0 dist/rheuma-dx-release.zip `
  --title "rheuma-dx 1.2.0" --notes-file RELEASE_NOTES.md
```

## Docker digest

Тег может переехать; digest — нет:

```powershell
docker inspect --format='{{index .RepoDigests 0}}' postgres:16-alpine
# postgres:16-alpine@sha256:...
```

Подставьте полученный digest в `deployment/docker-compose.yml`, если нужна воспроизводимость сборки.

## MLflow (опционально)

Если нужен реестр моделей, `mlflow server` + логирование bundle: `mlflow.log_artifact("artifacts/model.joblib")`. В текущей поставке используется файловый реестр + release-bundle, без внешней зависимости.
