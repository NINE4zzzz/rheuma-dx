"""API security helpers: rate limiting, audit logging and headers."""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.utils.secrets import secret


class RateLimiter:
    """Fixed-window limiter: Redis when available, in-process otherwise."""

    def __init__(self) -> None:
        self._memory: dict[str, deque] = defaultdict(deque)
        self._lock = threading.Lock()
        self._redis: Any = None
        self._redis_checked = False

    def _redis_client(self):
        if not self._redis_checked:
            self._redis_checked = True
            url = secret("REDIS_URL")
            if url:
                try:
                    import redis

                    client = redis.Redis.from_url(
                        url, socket_connect_timeout=0.5, socket_timeout=0.5
                    )
                    client.ping()
                    self._redis = client
                except Exception:  # noqa: BLE001 - fallback to memory
                    self._redis = None
        return self._redis

    def allow(self, key: str) -> tuple[bool, int]:
        limit = int(os.getenv("RATE_LIMIT_PER_MINUTE", "0") or 0)
        if limit <= 0:
            return True, 0
        client = self._redis_client()
        if client is not None:
            window = int(time.time() // 60)
            redis_key = f"rheuma:rate:{key}:{window}"
            try:
                count = int(client.incr(redis_key))
                if count == 1:
                    client.expire(redis_key, 65)
                if count > limit:
                    ttl = int(client.ttl(redis_key) or 60)
                    return False, max(1, ttl)
                return True, 0
            except Exception:  # noqa: BLE001 - Redis failure must not block traffic
                self._redis = None

        now = time.monotonic()
        with self._lock:
            hits = self._memory[key]
            while hits and now - hits[0] >= 60:
                hits.popleft()
            if len(hits) >= limit:
                return False, max(1, int(60 - (now - hits[0])))
            hits.append(now)
        return True, 0

    def reset(self) -> None:
        """Clear local state (used by tests)."""
        with self._lock:
            self._memory.clear()
        self._redis = None
        self._redis_checked = False


class AuditLogger:
    """Append-only JSONL audit of protected requests (never logs the key)."""

    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path else None
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        if self._path is not None:
            return self._path
        return Path(os.getenv("AUDIT_LOG_PATH", "logs/api_audit.jsonl"))

    @staticmethod
    def fingerprint(api_key: str | None) -> str | None:
        if not api_key:
            return None
        return hashlib.sha256(api_key.encode()).hexdigest()[:12]

    def log(
        self,
        *,
        request_id: str,
        method: str,
        path: str,
        status: int,
        client: str | None,
        api_key: str | None,
        latency_ms: float,
    ) -> None:
        payload = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "request_id": request_id,
            "method": method,
            "path": path,
            "status": int(status),
            "client": client,
            "api_key_fingerprint": self.fingerprint(api_key),
            "latency_ms": round(float(latency_ms), 2),
        }
        try:
            path_obj = self.path
            path_obj.parent.mkdir(parents=True, exist_ok=True)
            with self._lock, path_obj.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except OSError:
            # Auditing must never break the clinical request.
            pass


def apply_security_headers(response, scheme: str = "http") -> None:
    """Conservative headers for the API and the bundled UI."""
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault(
        "Permissions-Policy", "geolocation=(), microphone=(), camera=()"
    )
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; font-src 'self' data:; frame-ancestors 'none'",
    )
    if scheme == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )
