"""Thin client for a Confluent-compatible Schema Registry REST API."""
from __future__ import annotations

import json

import httpx


class SchemaRegistryClient:
    def __init__(self, base_url: str, timeout: float = 10.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def register(self, subject: str, schema: dict, schema_type: str = "JSON") -> int:
        response = httpx.post(
            f"{self.base_url}/subjects/{subject}/versions",
            json={"schema": json.dumps(schema), "schemaType": schema_type},
            timeout=self.timeout,
        )
        response.raise_for_status()
        return int(response.json()["id"])

    def latest(self, subject: str) -> dict:
        response = httpx.get(
            f"{self.base_url}/subjects/{subject}/versions/latest", timeout=self.timeout
        )
        response.raise_for_status()
        return json.loads(response.json()["schema"])

    def ensure_registered(self, subject: str, schema: dict) -> int:
        """Register when absent and return the schema id (no duplicate version)."""
        response = httpx.get(
            f"{self.base_url}/subjects/{subject}/versions/latest", timeout=self.timeout
        )
        if response.status_code == 404:
            return self.register(subject, schema)
        response.raise_for_status()
        latest = response.json()
        if json.loads(latest["schema"]) == schema:
            return int(latest["id"])
        return self.register(subject, schema)
