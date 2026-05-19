"""Fixed paths for the local feature extraction job."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw" / "sftp"
PROCESSED_DATA_ROOT = PROJECT_ROOT / "data" / "processed"
MANIFEST_PATH = PROCESSED_DATA_ROOT / "episodes.jsonl"
FEATURES_DIR = PROCESSED_DATA_ROOT / "features"
PROGRESS_EVERY = 5000

