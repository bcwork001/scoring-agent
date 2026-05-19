"""Feature extraction orchestration and output validation."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, TextIO

from feature_extraction.dataset import load_episode
from feature_extraction.episode_discovery import Episode
from feature_extraction.extractors.input_features import INPUT_FEATURE_DIM, extract_input_features
from feature_extraction.extractors.output_features import OUTPUT_FEATURE_DIM, extract_output_features
from feature_extraction.extractors.script_features import (
    SCRIPT_FEATURE_DIM,
    extract_script_features_and_graph,
)

logger = logging.getLogger(__name__)

FEATURE_FILES = {
    "input": ("input_features.jsonl", INPUT_FEATURE_DIM),
    "script": ("script_features.jsonl", SCRIPT_FEATURE_DIM),
    "graph": ("script_graphs.jsonl", None),
    "output": ("output_features.jsonl", OUTPUT_FEATURE_DIM),
}


class FeatureValidationError(RuntimeError):
    """Raised when generated feature files are incomplete or misaligned."""


def _feature_path(output_dir: Path, key: str) -> Path:
    filename, _dim = FEATURE_FILES[key]
    return output_dir / filename


def _open_writers(output_dir: Path) -> dict[str, TextIO]:
    output_dir.mkdir(parents=True, exist_ok=True)
    return {key: open(_feature_path(output_dir, key), "w", encoding="utf-8") for key in FEATURE_FILES}


def _write_jsonl(fh: TextIO, payload: dict[str, Any]) -> None:
    fh.write(json.dumps(payload, ensure_ascii=False) + "\n")


def validate_feature_files(
    output_dir: Path,
    *,
    expected_episode_ids: list[str] | None = None,
) -> dict[str, int]:
    """Validate feature JSONL files and return per-file row counts."""
    counts: dict[str, int] = {}
    reference_ids: list[str] | None = None

    for key, (_filename, expected_dim) in FEATURE_FILES.items():
        path = _feature_path(output_dir, key)
        if not path.exists():
            raise FeatureValidationError(f"Missing feature file: {path}")

        ids: list[str] = []
        seen: set[str] = set()
        with open(path, encoding="utf-8") as fh:
            for line_no, line in enumerate(fh, start=1):
                row = _load_feature_row(path, line, line_no)
                episode_id = row["episode_id"]
                if episode_id in seen:
                    raise FeatureValidationError(f"{path}:{line_no} duplicate id {episode_id}")
                seen.add(episode_id)
                ids.append(episode_id)
                _validate_payload_shape(path, line_no, key, row, expected_dim)

        counts[key] = len(ids)
        if expected_episode_ids is not None and ids != expected_episode_ids:
            raise FeatureValidationError(
                f"{path} ids do not match manifest order "
                f"({len(ids)} rows vs {len(expected_episode_ids)} expected)"
            )
        if reference_ids is None:
            reference_ids = ids
        elif ids != reference_ids:
            raise FeatureValidationError(f"{path} ids do not align with other feature files")

    return counts


def _load_feature_row(path: Path, line: str, line_no: int) -> dict[str, Any]:
    try:
        row = json.loads(line)
    except json.JSONDecodeError as exc:
        raise FeatureValidationError(f"{path}:{line_no} is not valid JSON: {exc}") from exc

    episode_id = row.get("episode_id")
    if not isinstance(episode_id, str) or not episode_id:
        raise FeatureValidationError(f"{path}:{line_no} missing episode_id")
    return row


def _validate_payload_shape(
    path: Path,
    line_no: int,
    key: str,
    row: dict[str, Any],
    expected_dim: int | None,
) -> None:
    if expected_dim is not None:
        vector = row.get("feature_vector")
        if not isinstance(vector, list) or len(vector) != expected_dim:
            raise FeatureValidationError(
                f"{path}:{line_no} feature_vector length mismatch (expected {expected_dim})"
            )
        return

    if key == "graph":
        if not isinstance(row.get("nodes"), list) or not isinstance(row.get("edges"), list):
            raise FeatureValidationError(f"{path}:{line_no} graph payload malformed")
        return

    raise FeatureValidationError(f"{path}:{line_no} unknown feature file key {key}")


def extract_all(
    episodes: list[Episode],
    output_dir: Path,
    *,
    progress_every: int = 1000,
) -> dict[str, int]:
    """Extract features for all *episodes* and write aligned JSONL outputs."""
    writers = _open_writers(output_dir)
    stats = {"ok": 0, "error": 0}
    started_at = time.perf_counter()

    try:
        for idx, episode in enumerate(episodes, start=1):
            if idx == 1 or idx % progress_every == 0:
                elapsed = time.perf_counter() - started_at
                eps = idx / elapsed if elapsed > 0 else 0
                logger.info("Progress: %d / %d (%.0f eps/s)", idx, len(episodes), eps)

            data = load_episode(episode)
            input_features = extract_input_features(episode.episode_id, data.input_data)
            script_features, script_graph = extract_script_features_and_graph(
                episode.episode_id,
                data.script_text,
            )
            output_features = extract_output_features(episode.episode_id, data.output_data)

            _write_jsonl(writers["input"], input_features.to_dict())
            _write_jsonl(writers["script"], script_features.to_dict())
            _write_jsonl(writers["graph"], script_graph.to_dict())
            _write_jsonl(writers["output"], output_features.to_dict())
            stats["ok"] += 1
    except Exception:
        stats["error"] += 1
        _close_writers(writers)
        raise
    else:
        _close_writers(writers)

    expected_ids = [episode.episode_id for episode in episodes]
    validate_feature_files(output_dir, expected_episode_ids=expected_ids)

    elapsed = time.perf_counter() - started_at
    logger.info(
        "Feature extraction complete: %d ok, %d errors in %.1f seconds.",
        stats["ok"],
        stats["error"],
        elapsed,
    )
    return stats


def _close_writers(writers: dict[str, TextIO]) -> None:
    for writer in writers.values():
        if not writer.closed:
            writer.close()
