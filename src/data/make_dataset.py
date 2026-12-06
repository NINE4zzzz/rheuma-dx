"""Create the canonical prepared dataset and the stratified splits.

Usage::

    python -m src.data.make_dataset
"""
from __future__ import annotations

from src.data.preprocessing import prepare_dataset, save_splits, split_dataset
from src.utils.io import PROCESSED_DIR, ensure_dirs, save_json
from src.utils.logging import get_logger
from src.utils.seeds import set_seed

logger = get_logger(__name__)


def main() -> None:
    """Run preparation + splitting and persist the artefacts."""
    set_seed()
    ensure_dirs()
    prepared, qc = prepare_dataset()
    prepared.to_csv(PROCESSED_DIR / "prepared.csv", index=False, encoding="utf-8")
    save_json(qc, PROCESSED_DIR / "data_quality.json")
    train, val, test = split_dataset(prepared)
    save_splits(train, val, test, out_dir=PROCESSED_DIR)
    logger.info("Splits saved: train=%d val=%d test=%d", len(train), len(val), len(test))


if __name__ == "__main__":
    main()
