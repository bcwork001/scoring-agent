import json

from feature_extraction.dataset import load_episode
from feature_extraction.episode_discovery import Episode


def test_load_episode_preserves_malformed_output_json(tmp_path):
    episode_dir = tmp_path / "raw" / "sftp" / ("a" * 32) / "-1" / "-1" / "-1" / "tr_1"
    episode_dir.mkdir(parents=True)
    (episode_dir / "input.json").write_text(json.dumps({"args": ["status"]}), encoding="utf-8")
    (episode_dir / "prev_script.py").write_text("def main():\n    return 1\n", encoding="utf-8")
    (episode_dir / "output.json").write_text("", encoding="utf-8")

    data = load_episode(
        Episode(
            episode_id="aaaaaaaa/tr_1",
            agent_hash="a" * 32,
            trace_id="tr_1",
            input_path=str(episode_dir / "input.json"),
            script_path=str(episode_dir / "prev_script.py"),
            output_path=str(episode_dir / "output.json"),
        )
    )

    assert data.input_data == {"args": ["status"]}
    assert data.output_data["_parse_error"] == "Expecting value"
