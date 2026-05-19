"""Raw episode loading utilities for deterministic feature extraction."""

from __future__ import annotations

import json
from dataclasses import dataclass
from json import JSONDecodeError
from pathlib import Path
from typing import Any

from feature_extraction.episode_discovery import Episode


@dataclass
class EpisodeData:
    """Loaded content of a single raw episode."""

    episode_id: str
    agent_hash: str
    trace_id: str
    input_data: dict[str, Any]
    script_text: str
    output_data: dict[str, Any]


def _load_json_object(path: str, *, default: dict[str, Any]) -> dict[str, Any]:
    """Load a JSON object, preserving malformed JSON as structured data."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    try:
        data = json.loads(text)
    except JSONDecodeError as exc:
        fallback = dict(default)
        fallback.update(
            {
                "_parse_error": exc.msg,
                "_parse_error_pos": exc.pos,
                "_raw_text": text[:1000],
            }
        )
        return fallback

    if isinstance(data, dict):
        return data

    fallback = dict(default)
    fallback["_non_object_json"] = data
    return fallback


def load_episode(episode: Episode) -> EpisodeData:
    """Read the three raw files for *episode*."""
    input_data = _load_json_object(episode.input_path, default={"args": []})
    script_text = Path(episode.script_path).read_text(encoding="utf-8", errors="replace")
    output_data = _load_json_object(episode.output_path, default={})

    return EpisodeData(
        episode_id=episode.episode_id,
        agent_hash=episode.agent_hash,
        trace_id=episode.trace_id,
        input_data=input_data,
        script_text=script_text,
        output_data=output_data,
    )
