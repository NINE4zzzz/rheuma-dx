"""Package the deployable artefacts into a GitHub Release zip.

Usage::

    python scripts/package_release.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib

from src.utils.artifacts import build_manifest, create_release_bundle, write_manifest
from src.utils.io import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Package a release bundle.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "dist" / "rheuma-dx-release.zip")
    args = parser.parse_args()
    bundle = joblib.load(args.root / "artifacts" / "model.joblib")
    version = str(bundle.get("metadata", {}).get("version", "0.0.0"))
    manifest = build_manifest(args.root)
    write_manifest(manifest, args.root / "artifacts" / "manifest.json")
    output = create_release_bundle(args.root, args.output, version, manifest)
    print(json.dumps({"version": version, "bundle": str(output), "bytes": output.stat().st_size}, indent=2))


if __name__ == "__main__":
    main()
