# Контракты данных и миграции

## Контракты

`src/data/contracts.py` описывает обязательные колонки, типы, диапазоны, null-rate и уникальность для слоёв:

- `raw` - исходные лабораторные записи;
- `cleaned` - очищенные данные с `patient_id`;
- `features` - `MODEL_FEATURES` + `split` + `disease`;
- `enriched` - справочник антител.

ETL вызывает `assert_contract` после чтения raw, после очистки и после подготовки признаков. При нарушении пайплайн останавливается, а не пишет битые данные в feature store. Отчёт сохраняется в `artifacts/data_contracts.json`:

```json
{"contracts": {"raw": {"status": "PASS"}, "cleaned": {"status": "PASS"}, "features": {"status": "PASS"}}}
```

## Миграции

Базовые схемы создаются `src.etl_pipeline --init` (`sql/schema.sql`, `sql/layers.sql`, `sql/feature_store.sql`). Дальнейшие изменения - файлы в `sql/migrations/`:

```powershell
python -m src.db.migrate --status
python -m src.db.migrate --apply
python -m src.db.migrate --dry-run
```

Применённые версии хранятся в `public.schema_migrations` вместе с SHA-256. Изменять уже применённую миграцию нельзя: runner вернёт `checksum_mismatch`, нужно создать новую.

Текущие миграции:
- `0001_shadow_predictions.sql` - таблица парных shadow-предсказаний;
- `0002_analytical_indexes.sql` - индексы для аналитики.

## Эксплуатация

- Перед миграцией - бэкап: `docker exec rheuma-dx-postgres-1 pg_dump -U rheuma rheuma > backup.sql`.
- ETL идемпотентен: запись слоя идёт одной транзакцией.
- Для больших объёмов: партиционирование `predictions.patient_predictions` по `created_at` и `fs.patient_features_history` по времени.
