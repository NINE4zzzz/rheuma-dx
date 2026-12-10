"""Compatibility wrapper for the periodic monitoring exporter.

The implementation lives in :mod:`src.monitoring.job` so it can also run from
the API image inside Docker Compose.
"""
from src.monitoring.job import main

if __name__ == "__main__":
    main()
