from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys
import types

import pytest

import scoring_agent
from scoring_agent.calibration import RiskCalibration
from scoring_agent.command_features import INPUT_FEATURE_DIM, extract_command_features, normalize_command_payload
from scoring_agent.model import CommandRiskResult, CommandRiskScorer, MissingModelArtifactError


_TEST_JWT_SECRET = "test-scoring-api-secret-with-at-least-32-bytes"
_TEST_CLIENT_ID = "scoring-agent-client"
_TEST_CLIENT_SECRET = "test-client-secret"
_TEST_ISSUER = "scoring-agent"
_TEST_AUDIENCE = "scoring-agent-api"


def _set_auth_env(monkeypatch):
    monkeypatch.setenv("SCORING_AGENT_JWT_SECRET", _TEST_JWT_SECRET)
    monkeypatch.setenv("SCORING_AGENT_CLIENT_ID", _TEST_CLIENT_ID)
    monkeypatch.setenv("SCORING_AGENT_CLIENT_SECRET", _TEST_CLIENT_SECRET)
    monkeypatch.setenv("SCORING_AGENT_TOKEN_ISSUER", _TEST_ISSUER)
    monkeypatch.setenv("SCORING_AGENT_TOKEN_AUDIENCE", _TEST_AUDIENCE)
    monkeypatch.setenv("SCORING_AGENT_ACCESS_TOKEN_MINUTES", "30")


def _token_form(
    *,
    grant_type: str = "client_credentials",
    client_id: str = _TEST_CLIENT_ID,
    client_secret: str = _TEST_CLIENT_SECRET,
) -> dict[str, str]:
    return {
        "grant_type": grant_type,
        "client_id": client_id,
        "client_secret": client_secret,
    }


def _make_jwt(
    jwt_module,
    secret: str = _TEST_JWT_SECRET,
    *,
    expires_in_seconds: int = 300,
    include_exp: bool = True,
    issuer: str = _TEST_ISSUER,
    audience: str = _TEST_AUDIENCE,
):
    now = datetime.now(timezone.utc)
    payload = {
        "sub": _TEST_CLIENT_ID,
        "iss": issuer,
        "aud": audience,
        "iat": now,
    }
    if include_exp:
        payload["exp"] = now + timedelta(seconds=expires_in_seconds)
    return jwt_module.encode(payload, secret, algorithm="HS256")


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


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
    pytest.importorskip("jwt")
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

    _set_auth_env(monkeypatch)
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(lambda cls, model_dir: FakeScorer()))
    app = api.create_app("unused")
    client = TestClient(app)

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/openapi.json").status_code == 200
    token_response = client.post("/token", data=_token_form())
    assert token_response.status_code == 200
    access_token = token_response.json()["access_token"]
    response = client.post(
        "/score",
        headers=_auth_headers(access_token),
        json={"cmd": "status", "args": ["--json"]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "risk_score": 12.0,
        "risk_level": "low",
        "reasons": [],
        "model_version": "consequence-pattern-risk-v1",
    }
    assert client.post("/score", headers=_auth_headers(access_token), json={"args": []}).status_code == 422


def test_fastapi_token_endpoint_issues_valid_access_token(monkeypatch):
    pytest.importorskip("fastapi")
    jwt = pytest.importorskip("jwt")
    from fastapi.testclient import TestClient
    from scoring_agent import api

    class FakeScorer:
        def score(self, cmd, args=None):
            return CommandRiskResult(risk_score=12.0, risk_level="low", reasons=[])

    _set_auth_env(monkeypatch)
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(lambda cls, model_dir: FakeScorer()))
    app = api.create_app("unused")
    client = TestClient(app)

    response = client.post("/token", data=_token_form())

    assert response.status_code == 200
    payload = response.json()
    assert payload["token_type"] == "bearer"
    assert payload["expires_in"] == 1800
    decoded = jwt.decode(
        payload["access_token"],
        _TEST_JWT_SECRET,
        algorithms=["HS256"],
        issuer=_TEST_ISSUER,
        audience=_TEST_AUDIENCE,
    )
    assert decoded["sub"] == _TEST_CLIENT_ID


def test_fastapi_token_endpoint_rejects_invalid_client_credentials(monkeypatch):
    pytest.importorskip("fastapi")
    pytest.importorskip("jwt")
    from fastapi.testclient import TestClient
    from scoring_agent import api

    class FakeScorer:
        def score(self, cmd, args=None):
            return CommandRiskResult(risk_score=12.0, risk_level="low", reasons=[])

    _set_auth_env(monkeypatch)
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(lambda cls, model_dir: FakeScorer()))
    app = api.create_app("unused")
    client = TestClient(app)

    cases = [
        (_token_form(client_id="wrong-client"), 401, "Invalid client credentials."),
        (_token_form(client_secret="wrong-secret"), 401, "Invalid client credentials."),
        (_token_form(grant_type="password"), 400, "Unsupported grant_type."),
        ({"client_id": _TEST_CLIENT_ID, "client_secret": _TEST_CLIENT_SECRET}, 400, "Unsupported grant_type."),
    ]

    for form_data, status_code, detail in cases:
        response = client.post("/token", data=form_data)

        assert response.status_code == status_code
        assert response.json()["detail"] == detail


def test_fastapi_score_rejects_invalid_jwt(monkeypatch):
    pytest.importorskip("fastapi")
    jwt = pytest.importorskip("jwt")
    from fastapi.testclient import TestClient
    from scoring_agent import api

    class FakeScorer:
        def score(self, cmd, args=None):
            return CommandRiskResult(risk_score=12.0, risk_level="low", reasons=[])

    _set_auth_env(monkeypatch)
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(lambda cls, model_dir: FakeScorer()))
    app = api.create_app("unused")
    client = TestClient(app)

    cases = [
        ({}, "Missing bearer token."),
        ({"Authorization": "Basic not-a-bearer-token"}, "Missing bearer token."),
        (_auth_headers("not-a-jwt"), "Invalid bearer token."),
        (_auth_headers(_make_jwt(jwt, secret="wrong-secret-with-at-least-32-bytes")), "Invalid bearer token."),
        (_auth_headers(_make_jwt(jwt, expires_in_seconds=-60)), "JWT has expired."),
        (_auth_headers(_make_jwt(jwt, include_exp=False)), "JWT is missing the required exp claim."),
        (_auth_headers(_make_jwt(jwt, issuer="wrong-issuer")), "Invalid bearer token."),
        (_auth_headers(_make_jwt(jwt, audience="wrong-audience")), "Invalid bearer token."),
    ]

    for headers, detail in cases:
        response = client.post("/score", headers=headers, json={"cmd": "status"})

        assert response.status_code == 401
        assert response.json()["detail"] == detail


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
    _set_auth_env(monkeypatch)
    monkeypatch.setattr(api.CommandRiskScorer, "from_model_dir", classmethod(fake_from_model_dir))

    api.create_app()

    assert captured["model_dir"] == str(tmp_path / "current")


def test_fastapi_requires_jwt_secret(monkeypatch, tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("jwt")
    from scoring_agent import api

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCORING_AGENT_JWT_SECRET", raising=False)
    monkeypatch.setattr(api, "load_dotenv", lambda: False)

    with pytest.raises(RuntimeError, match="SCORING_AGENT_JWT_SECRET"):
        api.create_app("unused")


def test_api_main_runs_uvicorn_with_env_host_and_port(monkeypatch):
    from scoring_agent import api

    captured = {}
    fake_uvicorn = types.SimpleNamespace(
        run=lambda app, **kwargs: captured.update({"app": app, **kwargs})
    )
    monkeypatch.setitem(sys.modules, "uvicorn", fake_uvicorn)
    monkeypatch.setenv("SCORING_AGENT_API_HOST", "0.0.0.0")
    monkeypatch.setenv("SCORING_AGENT_API_PORT", "8001")
    monkeypatch.setattr(api, "load_dotenv", lambda: False)

    api.main()

    assert captured == {
        "app": "scoring_agent.api:create_app",
        "factory": True,
        "host": "0.0.0.0",
        "port": 8001,
    }


def test_api_main_rejects_invalid_port(monkeypatch):
    from scoring_agent import api

    monkeypatch.setenv("SCORING_AGENT_API_HOST", "127.0.0.1")
    monkeypatch.setenv("SCORING_AGENT_API_PORT", "not-a-port")
    monkeypatch.setattr(api, "load_dotenv", lambda: False)

    with pytest.raises(RuntimeError, match="SCORING_AGENT_API_PORT"):
        api.main()
