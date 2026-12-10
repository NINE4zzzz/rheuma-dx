"""Tests for the artefact manifest and release bundle."""
from __future__ import annotations

import hashlib
import json
import zipfile

from src.utils.artifacts import build_manifest, create_release_bundle, sha256_file, write_manifest


def test_manifest_hashes_and_flags_missing(tmp_path) -> None:
    (tmp_path / "a.bin").write_bytes(b"alpha")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "b.bin").write_bytes(b"beta")
    manifest = build_manifest(tmp_path, ["a.bin", "nested/b.bin", "missing.bin"])
    by_path = {entry["path"]: entry for entry in manifest["files"]}
    assert by_path["a.bin"]["sha256"] == hashlib.sha256(b"alpha").hexdigest()
    assert by_path["nested/b.bin"]["bytes"] == 4
    assert by_path["missing.bin"]["missing"] is True
    assert sha256_file(tmp_path / "a.bin") == by_path["a.bin"]["sha256"]


def test_write_manifest_roundtrip(tmp_path) -> None:
    manifest = build_manifest(tmp_path, [])
    output = write_manifest(manifest, tmp_path / "out" / "manifest.json")
    loaded = json.loads(output.read_text(encoding="utf-8"))
    assert loaded["files"] == []
    assert loaded["generated_at"]


def test_release_bundle_contains_manifest_and_notes(tmp_path) -> None:
    (tmp_path / "README.md").write_text("readme", encoding="utf-8")
    (tmp_path / "model.bin").write_bytes(b"model")
    manifest = build_manifest(tmp_path, ["model.bin"])
    bundle = create_release_bundle(tmp_path, tmp_path / "dist" / "release.zip", "1.2.3", manifest)
    with zipfile.ZipFile(bundle) as archive:
        names = set(archive.namelist())
        assert "model.bin" in names
        assert "README.md" in names
        assert "manifest.json" in names
        assert "RELEASE_NOTES.md" in names
        notes = archive.read("RELEASE_NOTES.md").decode("utf-8")
        assert "rheuma-dx 1.2.3" in notes
