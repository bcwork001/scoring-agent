from feature_extraction.extractors.input_features import INPUT_FEATURE_DIM, extract_input_features
from feature_extraction.extractors.output_features import OUTPUT_FEATURE_DIM, extract_output_features
from feature_extraction.extractors.script_features import (
    SCRIPT_FEATURE_DIM,
    extract_script_features_and_graph,
)


def test_input_features_include_command_text_and_expected_dim():
    features = extract_input_features(
        "ep1",
        {"args": ["login", "--token", "abc123", "https://example.com"]},
    )

    assert features.command_name == "login"
    assert features.command_text == "login --token abc123 https://example.com"
    assert features.has_url_arg is True
    assert features.has_secret_like_arg is True
    assert len(features.feature_vector) == INPUT_FEATURE_DIM


def test_output_features_schema_and_expected_dim():
    features = extract_output_features(
        "ep1",
        {"status": "ok", "url": "https://example.com/app", "port": 8080},
    )

    assert features.status_ok is True
    assert features.has_public_url is True
    assert features.has_port is True
    assert len(features.feature_vector) == OUTPUT_FEATURE_DIM


def test_script_features_and_graph_expected_dim():
    source = """
import os
import subprocess

def main(path):
    token = os.getenv("TOKEN")
    subprocess.run(["echo", token])
    open(path, "w").write("done")
"""
    features, graph = extract_script_features_and_graph("ep1", source)

    assert features.executes_process is True
    assert features.reads_environment is True
    assert features.writes_files is True
    assert len(features.feature_vector) == SCRIPT_FEATURE_DIM
    assert graph.episode_id == "ep1"
    assert graph.nodes

