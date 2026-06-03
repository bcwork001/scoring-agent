from pathlib import Path

import pytest

import scoring_agent
from scoring_agent.calibration import RiskCalibration
from scoring_agent.command_features import INPUT_FEATURE_DIM, extract_command_features, normalize_command_payload
from scoring_agent.model import CommandRiskResult, CommandRiskScorer, MissingModelArtifactError


def test_risk_calibration_maps_probability_to_score_and_level():
    calibration = RiskCalibration.from_dict({"score_mapping": {"low_max": 33.0, "high_min": 66.0}})

    assert calibration.score_probability(0.1)["risk_level"] == "low"
    assert calibration.score_probability(0.5)["risk_level"] == "medium"
    assert calibration.score_probability(0.9)["risk_level"] == "high"


def test_command_payload_normalization_and_feature_dim():
    assert normalize_command_payload("status") == {"args": ["status"]}
    assert normalize_command_payload("status", ["--json"]) == {"args": ["status", "--json"]}

    features = extract_command_features("login", ["--token", "abc"])

    assert len(features.feature_vector) == INPUT_FEATURE_DIM
    assert features.has_secret_like_arg is True
    assert features.credential_token_count == 2


def test_scoring_agent_runtime_api_imports_without_training_dependency():
    assert CommandRiskScorer is not None
    assert callable(scoring_agent.create_app)

    result = CommandRiskResult(
        risk_score=87.5,
        risk_level="high",
        reasons=["network_intent"],
    )

    assert result.to_dict()["model_version"] == "consequence-pattern-risk-v1"


def test_scoring_agent_runtime_does_not_depend_on_training_package():
    model_source = (Path(__file__).resolve().parents[1] / "src" / "scoring_agent" / "model.py").read_text(
        encoding="utf-8"
    )

    assert "from training" not in model_source
    assert "import training" not in model_source


def test_missing_model_artifact_error_is_clear(tmp_path):
    with pytest.raises(MissingModelArtifactError, match="consequence_pattern_best.pt"):
        CommandRiskScorer.from_model_dir(tmp_path)


def test_fastapi_score_contract_with_mocked_scorer(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from scoring_agent import api

    class FakeScorer:
        def score(self, cmd, args=None):
            assert cmd == "status"
            assert args == ["--json"]
            return CommandRiskResult(
                risk_score=12.0,
                risk_level="low",
                reasons=[],
            )

    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(lambda cls, model_dir: FakeScorer()))
    app = api.create_app("unused")
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/openapi.json").status_code == 200
    response = client.post("/score", json={"cmd": "status", "args": ["--json"]})

    assert response.status_code == 200
    assert response.json() == {
        "risk_score": 12.0,
        "risk_level": "low",
        "reasons": [],
        "model_version": "consequence-pattern-risk-v1",
    }
    assert client.post("/score", json={"args": []}).status_code == 422


def test_fastapi_uses_model_dir_from_env_when_not_explicit(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    from scoring_agent import api

    captured = {}

    class FakeScorer:
        def score(self, cmd, args=None):
            return CommandRiskResult(risk_score=1.0, risk_level="low", reasons=[])

    def fake_from_model_dir(cls, model_dir):
        captured["model_dir"] = model_dir
        return FakeScorer()

    monkeypatch.setenv("SCORING_AGENT_MODEL_DIR", str(tmp_path / "current"))
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(fake_from_model_dir))

    api.create_app()

    assert captured["model_dir"] == str(tmp_path / "current")
