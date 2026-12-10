# Версионирование данных (DVC)

DVC инициализирован в проекте; `data/processed` отслеживается файлом `data/processed.dvc`. Сами данные в Git не попадают.

## Базовые команды

```powershell
# текущее состояние
.venv\Scripts\dvc.exe status

# добавить/обновить версию данных
.venv\Scripts\dvc.exe add data\processed

# настроить удалённое хранилище (пример: локальный диск или S3)
.venv\Scripts\dvc.exe remote add -d storage s3://my-bucket/rheuma-dvc
.venv\Scripts\dvc.exe push
.venv\Scripts\dvc.exe pull

# восстановить данные из текущей версии
.venv\Scripts\dvc.exe checkout
```

## Что версионировать

| Данные | Команда | Примечание |
|---|---|---|
| `data/processed` | `dvc add data/processed` | Уже сделано |
| `data/raw` | `dvc add data/raw` | Исходный Excel; нужен remote, так как данные не распространяются |
| `artifacts/model.joblib` | GitHub Release / Git LFS | Модель 1.7 МБ, версия в `metadata.version` |
| Код и конфиги | Git | Обычные коммиты |

## Связка с манифестом

`scripts/build_manifest.py` дополнительно фиксирует SHA-256 артефактов (`artifacts/manifest.json`), поэтому версию данных можно сверить независимо от DVC:

```powershell
.venv\Scripts\python.exe scripts\build_manifest.py
```
