"""Content-addressed artefact manifest and release packaging."""
from __future__ import annotations

import hashlib
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_PATHS = [
    "artifacts/model.joblib",
    "artifacts/model.sha256",
    "artifacts/metrics.json",
    "artifacts/postprocessing_audit.json",
    "artifacts/ab_test_results.json",
    "artifacts/rare_experiment.json",
    "data/reference/antibody_associations_enriched.csv",
    "requirements-lock.txt",
    "docs/report.pdf",
    "docs/presentation.pdf",
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_manifest(root: Path, paths: list[str] | None = None) -> dict:
    """Hash a set of project files; missing files are reported, not fatal."""
    root = Path(root)
    entries = []
    for relative in DEFAULT_PATHS if paths is None else paths:
        path = root / relative
        if path.exists() and path.is_file():
            entries.append(
                {
                    "path": relative.replace("\\", "/"),
                    "sha256": sha256_file(path),
                    "bytes": path.stat().st_size,
                }
            )
        else:
            entries.append({"path": relative.replace("\\", "/"), "missing": True})
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "files": entries,
    }


def write_manifest(manifest: dict, output: Path) -> Path:
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return output


def create_release_bundle(
    root: Path,
    output: Path,
    version: str,
    manifest: dict,
    extra_files: list[str] | None = None,
) -> Path:
    """Zip the manifest-listed files plus documentation for a GitHub Release."""
    root = Path(root)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [entry["path"] for entry in manifest["files"] if not entry.get("missing")]
    files += extra_files or ["README.md", "deployment/docker-compose.yml"]
    notes = (
        f"# rheuma-dx {version}\n\n"
        f"Release bundle generated {datetime.now(timezone.utc).isoformat()}.\n\n"
        "## Contents\n\n"
        "- Trained model bundle and SHA-256 sidecar\n"
        "- Metrics, post-processing audit, offline A/B and rare-class experiment\n"
        "- Enriched antibody reference data\n"
        "- Dependency lock file\n"
        "- Final report and presentation\n"
        "- `manifest.json` with SHA-256 for every file\n\n"
        "## Run\n\n"
        "```powershell\n"
        "docker compose -f deployment/docker-compose.yml up -d postgres redis kafka\n"
        "docker compose -f deployment/docker-compose.yml up -d --build api\n"
        "```\n\n"
        "The API verifies `artifacts/model.sha256` on startup.\n"
    )
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for relative in files:
            path = root / relative
            if path.exists() and path.is_file():
                archive.write(path, relative.replace("\\", "/"))
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
        archive.writestr("RELEASE_NOTES.md", notes)
    return output
