"""Tests for the secret-file helper."""
from __future__ import annotations

from src.utils.secrets import secret


def test_secret_reads_file_first(tmp_path, monkeypatch) -> None:
    path = tmp_path / "db_url"
    path.write_text("postgresql://from-file\n", encoding="utf-8")
    monkeypatch.setenv("DATABASE_URL_FILE", str(path))
    monkeypatch.setenv("DATABASE_URL", "postgresql://from-env")
    assert secret("DATABASE_URL") == "postgresql://from-file"


def test_secret_falls_back_to_env(monkeypatch) -> None:
    monkeypatch.delenv("API_KEY_FILE", raising=False)
    monkeypatch.setenv("API_KEY", "env-key")
    assert secret("API_KEY") == "env-key"


def test_secret_missing_file_falls_back(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("API_KEY_FILE", str(tmp_path / "absent"))
    monkeypatch.setenv("API_KEY", "env-key")
    assert secret("API_KEY") == "env-key"


def test_secret_default(monkeypatch) -> None:
    monkeypatch.delenv("SOMETHING_FILE", raising=False)
    monkeypatch.delenv("SOMETHING", raising=False)
    assert secret("SOMETHING", "fallback") == "fallback"
    assert secret("SOMETHING") is None
