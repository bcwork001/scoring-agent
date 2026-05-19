"""
Episode Discovery
=================
Recursively scans ``data/raw/sftp/`` to discover valid agent-execution
episodes. A valid episode is a directory that contains all three files:

* ``input.json``
* ``prev_script.py``
* ``output.json``

The output is a JSONL manifest written to
``data/processed/episodes.jsonl``.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

REQUIRED_FILES = frozenset({"input.json", "prev_script.py", "output.json"})


@dataclass(frozen=True, slots=True)
class Episode:
    """Represents a single discovered episode."""

    episode_id: str
    agent_hash: str
    trace_id: str
    input_path: str
    script_path: str
    output_path: str


def discover_episodes(raw_root: Path) -> Iterator[Episode]:
    """Yield :class:`Episode` instances found under *raw_root*.

    The expected layout is::

        raw_root/<agent_hash>/.../<trace_id>/
            input.json
            prev_script.py
            output.json

    Intermediate directory levels are traversed automatically. Episode
    directories are detected by the presence of the three required files.
    """
    if not raw_root.is_dir():
        raise FileNotFoundError(f"Raw data root not found: {raw_root}")

    for dirpath, _dirnames, filenames in os.walk(raw_root):
        if not REQUIRED_FILES.issubset(filenames):
            continue

        dir_path = Path(dirpath)
        try:
            rel = dir_path.relative_to(raw_root)
        except ValueError:
            continue

        parts = rel.parts
        if len(parts) < 2:
            logger.warning("Episode directory has unexpected depth: %s", dir_path)
            continue

        agent_hash = parts[0]
        trace_id = parts[-1]
        episode_id = f"{agent_hash[:8]}/{trace_id}"

        yield Episode(
            episode_id=episode_id,
            agent_hash=agent_hash,
            trace_id=trace_id,
            input_path=str(dir_path / "input.json"),
            script_path=str(dir_path / "prev_script.py"),
            output_path=str(dir_path / "output.json"),
        )


def write_manifest(episodes: list[Episode], output_path: Path) -> None:
    """Write *episodes* as JSONL to *output_path*."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        for ep in episodes:
            fh.write(json.dumps(asdict(ep), ensure_ascii=False) + "\n")
    logger.info("Wrote %d episodes to %s", len(episodes), output_path)


def read_manifest(manifest_path: Path) -> list[Episode]:
    """Read a JSONL manifest back into a list of :class:`Episode`."""
    episodes: list[Episode] = []
    with open(manifest_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                episodes.append(Episode(**json.loads(line)))
    return episodes


def validate_manifest(episodes: list[Episode]) -> dict[str, int]:
    """Validate that every manifest row references all required files."""
    stats = {"ok": 0, "missing": 0}
    for ep in episodes:
        paths = (ep.input_path, ep.script_path, ep.output_path)
        if all(Path(path).is_file() for path in paths):
            stats["ok"] += 1
        else:
            stats["missing"] += 1
            logger.warning("Episode %s has missing files: %s", ep.episode_id, paths)
    return stats
