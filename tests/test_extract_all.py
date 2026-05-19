import json

from feature_extraction.episode_discovery import discover_episodes
from feature_extraction.main import main as feature_extraction_main
from feature_extraction.pipeline import extract_all, validate_feature_files


def _write_episode(root, agent_hash, trace_id, command):
    episode_dir = root / agent_hash / "-1" / "-1" / "-1" / trace_id
    episode_dir.mkdir(parents=True)
    (episode_dir / "input.json").write_text(
        json.dumps({"args": [command, "--flag"]}),
        encoding="utf-8",
    )
    (episode_dir / "prev_script.py").write_text(
        "import os\n\ndef main():\n    return os.getenv('HOME')\n",
        encoding="utf-8",
    )
    (episode_dir / "output.json").write_text(
        json.dumps({"status": "ok", "result": command}),
        encoding="utf-8",
    )


def test_extract_all_writes_aligned_outputs(tmp_path):
    raw_root = tmp_path / "raw" / "sftp"
    _write_episode(raw_root, "a" * 32, "tr_1", "status")
    _write_episode(raw_root, "b" * 32, "tr_2", "login")
    episodes = list(discover_episodes(raw_root))

    output_dir = tmp_path / "features"
    stats = extract_all(episodes, output_dir, progress_every=1)
    counts = validate_feature_files(
        output_dir,
        expected_episode_ids=[episode.episode_id for episode in episodes],
    )

    assert stats == {"ok": 2, "error": 0}
    assert counts == {"input": 2, "script": 2, "graph": 2, "output": 2}
    assert not (output_dir / "risk_targets.jsonl").exists()


def test_feature_extraction_has_single_entrypoint():
    assert callable(feature_extraction_main)
