"""Write a SHA-256 manifest of the project's key artefacts.

Usage::

    python scripts/build_manifest.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

from src.utils.artifacts import build_manifest, write_manifest
from src.utils.io import PROJECT_ROOT


def main() -> None:
    parser = argparse.ArgumentParser(description="Build artefacts manifest.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "artifacts" / "manifest.json")
    args = parser.parse_args()
    manifest = build_manifest(args.root)
    write_manifest(manifest, args.output)
    print(f"manifest written to {args.output} ({len(manifest['files'])} entries)")


if __name__ == "__main__":
    main()
