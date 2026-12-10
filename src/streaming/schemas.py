"""Versioned streaming schemas with local validation and optional registry.

The pipeline validates every event against a JSON Schema before producing or
processing it.  If ``SCHEMA_REGISTRY_URL`` is set, the schema is fetched from a
Confluent-compatible registry; otherwise the checked-in file in ``schemas/`` is
used.  This keeps local/offline runs reproducible and gives a real registry path
in deployment.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "schemas"
SCHEMA_FILES = {
    "lab-results-value": SCHEMA_DIR / "lab_result_v1.json",
    "dlq-value": SCHEMA_DIR / "dlq_envelope_v1.json",
}


def _is_type(value, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "null":
        return value is None
    return True


def validate_instance(instance, schema: dict, path: str = "$") -> list[str]:
    """Minimal JSON-Schema validator for the subset used by the event contracts."""
    errors: list[str] = []
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_is_type(instance, name) for name in types):
            errors.append(f"{path}: expected type {types}, got {type(instance).__name__}")
            return errors
    if isinstance(instance, str):
        if "pattern" in schema and re.search(schema["pattern"], instance) is None:
            errors.append(f"{path}: does not match pattern {schema['pattern']}")
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: below minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: above maximum {schema['maximum']}")
    if isinstance(instance, dict):
        for name in schema.get("required", []):
            if name not in instance:
                errors.append(f"{path}: missing required property {name!r}")
        properties = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for name, value in instance.items():
            if name in properties:
                errors.extend(validate_instance(value, properties[name], f"{path}.{name}"))
            elif additional is False:
                errors.append(f"{path}: unexpected property {name!r}")
            elif isinstance(additional, dict):
                errors.extend(validate_instance(value, additional, f"{path}.{name}"))
    if isinstance(instance, list) and "items" in schema:
        for index, value in enumerate(instance):
            errors.extend(validate_instance(value, schema["items"], f"{path}[{index}]"))
    return errors


def load_local_schema(subject: str) -> dict:
    return json.loads(SCHEMA_FILES[subject].read_text(encoding="utf-8"))


def get_schema(subject: str) -> dict:
    """Latest schema from the registry when configured, otherwise the local file."""
    base_url = os.getenv("SCHEMA_REGISTRY_URL")
    if base_url:
        from src.streaming.schema_registry import SchemaRegistryClient

        return SchemaRegistryClient(base_url).latest(subject)
    return load_local_schema(subject)


def ensure_registered(subject: str) -> int | None:
    """Register the checked-in schema when a registry is configured."""
    base_url = os.getenv("SCHEMA_REGISTRY_URL")
    if not base_url:
        return None
    from src.streaming.schema_registry import SchemaRegistryClient

    return SchemaRegistryClient(base_url).ensure_registered(subject, load_local_schema(subject))


def validate_event(event: dict, subject: str = "lab-results-value") -> list[str]:
    return validate_instance(event, get_schema(subject))


def assert_valid_event(event: dict, subject: str = "lab-results-value") -> None:
    errors = validate_event(event, subject)
    if errors:
        raise ValueError("; ".join(errors))


def check_compatibility(old: dict, new: dict) -> dict:
    """Backward-compatibility check for the fields used by this project."""
    errors: list[str] = []
    old_required = set(old.get("required", []))
    new_required = set(new.get("required", []))
    added_required = new_required - old_required
    if added_required:
        errors.append(f"new required fields break old producers: {sorted(added_required)}")
    old_props = old.get("properties", {})
    new_props = new.get("properties", {})
    for name, old_schema in old_props.items():
        if name not in new_props:
            if new.get("additionalProperties") is False:
                errors.append(f"property {name!r} removed but additionalProperties=false")
            continue
        old_type = old_schema.get("type")
        new_type = new_props[name].get("type")
        old_types = set(old_type if isinstance(old_type, list) else [old_type])
        new_types = set(new_type if isinstance(new_type, list) else [new_type])
        if old_types - new_types:
            errors.append(f"property {name!r} type narrowed from {old_types} to {new_types}")
    return {"compatible": not errors, "errors": errors}
