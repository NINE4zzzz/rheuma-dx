"""Small helper for Docker/Kubernetes secret files.

``DATABASE_URL_FILE`` takes precedence over ``DATABASE_URL`` so a deployment can
mount a secret instead of putting credentials into the environment.
"""
from __future__ import annotations

import os
from pathlib import Path


def secret(name: str, default: str | None = None) -> str | None:
    """Read ``<NAME>_FILE`` when present, else ``<NAME>``, else ``default``."""
    file_path = os.getenv(f"{name}_FILE")
    if file_path:
        try:
            value = Path(file_path).read_text(encoding="utf-8").strip()
            if value:
                return value
        except OSError:
            pass
    return os.getenv(name, default)
