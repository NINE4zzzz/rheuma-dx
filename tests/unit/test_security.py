"""Tests for rate limiting, audit logging and security headers."""
from __future__ import annotations

import hashlib
import json

from src.api.security import AuditLogger, RateLimiter, apply_security_headers


def test_rate_limiter_memory_window(monkeypatch) -> None:
    monkeypatch.delenv("REDIS_URL", raising=False)
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "2")
    limiter = RateLimiter()
    assert limiter.allow("client")[0] is True
    assert limiter.allow("client")[0] is True
    allowed, retry = limiter.allow("client")
    assert allowed is False
    assert retry >= 1
    limiter.reset()
    assert limiter.allow("client")[0] is True


def test_rate_limiter_disabled(monkeypatch) -> None:
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "0")
    limiter = RateLimiter()
    for _ in range(10):
        assert limiter.allow("client")[0] is True


def test_audit_logger_writes_fingerprint_not_key(tmp_path) -> None:
    path = tmp_path / "audit.jsonl"
    logger = AuditLogger(path)
    logger.log(
        request_id="req-1",
        method="POST",
        path="/predict",
        status=200,
        client="127.0.0.1",
        api_key="super-secret",
        latency_ms=12.345,
    )
    text = path.read_text(encoding="utf-8")
    entry = json.loads(text.splitlines()[0])
    assert entry["request_id"] == "req-1"
    assert entry["api_key_fingerprint"] == hashlib.sha256(b"super-secret").hexdigest()[:12]
    assert "super-secret" not in text
    assert entry["latency_ms"] == 12.35


def test_security_headers() -> None:
    class Response:
        headers: dict = {}

    response = Response()
    apply_security_headers(response, "https")
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "Strict-Transport-Security" in response.headers


def test_security_headers_no_hsts_on_http() -> None:
    class Response:
        headers: dict = {}

    response = Response()
    apply_security_headers(response, "http")
    assert "Strict-Transport-Security" not in response.headers
