# Схемы streaming-событий

## Контракт

Событие лаборатории (`lab.result.features`, версия **1.0**):

```json
{
  "event_id": "32 hex chars",
  "event_type": "lab.result.features",
  "schema_version": "1.0",
  "patient_id": "P000001",
  "occurred_at": "2024-12-31T00:00:00+00:00",
  "features": {"age": 45.0, "esr": null, "...": "..."}
}
```

Файл схемы: `schemas/lab_result_v1.json`. DLQ-конверт: `schemas/dlq_envelope_v1.json`.

## Локальная валидация

Producer валидирует событие перед отправкой, consumer - перед обработкой. Невалидное событие уходит в `lab.results.dlq` с текстом ошибки и коммитом offset, чтобы не блокировать поток.

## Schema Registry

Если задан `SCHEMA_REGISTRY_URL`, схема берётся из registry, а не из файла:

```powershell
docker compose -f deployment/docker-compose.yml --profile schema up -d schema-registry
$env:SCHEMA_REGISTRY_URL='http://localhost:8081'
python -m src.streaming.producer --limit 10
```

Registry-сервис добавлен в compose как `schema-registry` (Confluent-compatible, профиль `schema`). Клиент - `src/streaming/schema_registry.py`; при отсутствии registry используется локальный JSON Schema.

## Совместимость

`check_compatibility(old, new)` запрещает:
- новые обязательные поля (ломают старых producer'ов);
- сужение типа существующего поля;
- удаление поля при `additionalProperties: false`.

Добавлять можно только необязательные поля. Ломающие изменения - новая версия схемы и новый топик/сабжект.
