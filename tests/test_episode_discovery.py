import json

from feature_extraction.episode_discovery import (
    discover_episodes,
    read_manifest,
    validate_manifest,
    write_manifest,
)


def _write_episode(root, agent_hash, trace_id, command="status"):
    episode_dir = root / agent_hash / "-1" / "-1" / "-1" / trace_id
    episode_dir.mkdir(parents=True)
    (episode_dir / "input.json").write_text(
        json.dumps({"args": [command]}),
        encoding="utf-8",
    )
    (episode_dir / "prev_script.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (episode_dir / "output.json").write_text(json.dumps({"status": "ok"}), encoding="utf-8")
    return episode_dir


def test_discover_write_read_and_validate_manifest(tmp_path):
    raw_root = tmp_path / "raw" / "sftp"
    _write_episode(raw_root, "a" * 32, "tr_1")
    _write_episode(raw_root, "b" * 32, "tr_2", command="login")

    episodes = list(discover_episodes(raw_root))
    assert [ep.episode_id for ep in episodes] == ["aaaaaaaa/tr_1", "bbbbbbbb/tr_2"]

    manifest_path = tmp_path / "processed" / "episodes.jsonl"
    write_manifest(episodes, manifest_path)
    round_tripped = read_manifest(manifest_path)

    assert round_tripped == episodes
    assert validate_manifest(round_tripped) == {"ok": 2, "missing": 0}
