"""Run the full offline feature extraction job."""

from __future__ import annotations

import logging
import os
from time import perf_counter

from feature_extraction.config import (
    FEATURES_DIR,
    MANIFEST_PATH,
    PROGRESS_EVERY,
    RAW_DATA_ROOT,
)
from feature_extraction.episode_discovery import (
    discover_episodes,
    validate_manifest,
    write_manifest,
)
from feature_extraction.pipeline import extract_all

logger = logging.getLogger(__name__)


def main() -> None:
    """Discover episodes and extract aligned feature JSONL files."""
    started_at = perf_counter()
    logging.basicConfig(
        level=os.environ.get("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )

    logger.info("Starting feature extraction raw_root=%s features_dir=%s", RAW_DATA_ROOT, FEATURES_DIR)
    episodes = list(discover_episodes(RAW_DATA_ROOT))
    logger.info("Discovered episodes count=%d", len(episodes))

    manifest_stats = validate_manifest(episodes)
    if manifest_stats["missing"]:
        logger.error("Episode manifest has missing files stats=%s", manifest_stats)
        raise SystemExit(1)

    write_manifest(episodes, MANIFEST_PATH)
    extraction_stats = extract_all(episodes, FEATURES_DIR, progress_every=PROGRESS_EVERY)

    elapsed_seconds = perf_counter() - started_at
    logger.info(
        "Finished feature extraction elapsed_seconds=%.2f extraction_stats=%s",
        elapsed_seconds,
        extraction_stats,
    )


if __name__ == "__main__":
    main()
