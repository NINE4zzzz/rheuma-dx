"""Minimal webhook receiver for Alertmanager (writes JSONL and stdout).

Run with::

    python -m src.monitoring.alert_sink
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class AlertHandler(BaseHTTPRequestHandler):
    log_path = Path(os.getenv("ALERT_SINK_PATH", "logs/alerts.jsonl"))

    def _reply(self, status: int, body: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        if self.path in ("/health", "/"):
            self._reply(200, b'{"status":"ok"}')
        else:
            self._reply(404, b'{"detail":"not found"}')

    def do_POST(self) -> None:  # noqa: N802 - http.server API
        if self.path != "/alerts":
            self._reply(404, b'{"detail":"not found"}')
            return
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            payload = {"raw": raw.decode("utf-8", "replace")}
        record = {"received_at": datetime.now(timezone.utc).isoformat(), "payload": payload}
        line = json.dumps(record, ensure_ascii=False)
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        except OSError:
            pass
        print(line, flush=True)
        self._reply(200, b'{"status":"received"}')

    def log_message(self, format: str, *args) -> None:  # noqa: A002 - stdlib signature
        return


def main() -> None:
    port = int(os.getenv("ALERT_SINK_PORT", "5001"))
    HTTPServer(("0.0.0.0", port), AlertHandler).serve_forever()


if __name__ == "__main__":
    main()
