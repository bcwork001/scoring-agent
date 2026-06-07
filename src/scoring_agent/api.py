"""FastAPI app factory for command-only risk scoring."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from dotenv import load_dotenv

try:
    from pydantic import BaseModel, Field
except ModuleNotFoundError:  # pragma: no cover - deployment dependency checked in create_app.
    BaseModel = object
    Field = None

from scoring_agent.model import CommandRiskScorer, OptionalInferenceDependencyError


@dataclass(frozen=True)
class AuthConfig:
    jwt_secret: str
    client_id: str
    client_secret: str
    issuer: str
    audience: str
    access_token_minutes: int

    @property
    def expires_in_seconds(self) -> int:
        return self.access_token_minutes * 60


if Field is not None:

    class ScoreRequest(BaseModel):
        cmd: str = Field(min_length=1)
        args: list[str] = Field(default_factory=list)

else:

    class ScoreRequest(BaseModel):  # pragma: no cover
        pass


def create_app(model_dir: Path | str | None = None):
    """Create the scoring API backed by Consequence Pattern risk artifacts."""
    try:
        import jwt
        from fastapi import Depends, FastAPI, Form, HTTPException, status
        from fastapi.security import HTTPBearer
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError(
            "Install fastapi, pydantic, python-multipart, and PyJWT to run the scoring API."
        ) from exc

    app = FastAPI(title="Scoring Agent", version="1.0.0")
    resolved_model_dir = _resolve_model_dir(model_dir)
    auth_config = _resolve_auth_config()
    bearer_scheme = HTTPBearer(auto_error=False)
    scorer = CommandRiskScorer.from_model_dir(resolved_model_dir)

    def issue_access_token() -> dict[str, object]:
        now = datetime.now(UTC)
        expires_at = now + timedelta(minutes=auth_config.access_token_minutes)
        access_token = jwt.encode(
            {
                "sub": auth_config.client_id,
                "iss": auth_config.issuer,
                "aud": auth_config.audience,
                "iat": now,
                "exp": expires_at,
            },
            auth_config.jwt_secret,
            algorithm="HS256",
        )
        return {
            "access_token": access_token,
            "token_type": "bearer",
            "expires_in": auth_config.expires_in_seconds,
        }

    def require_jwt(credentials=Depends(bearer_scheme)) -> dict[str, object]:
        if credentials is None or credentials.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Missing bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        try:
            return jwt.decode(
                credentials.credentials,
                auth_config.jwt_secret,
                algorithms=["HS256"],
                issuer=auth_config.issuer,
                audience=auth_config.audience,
                options={"require": ["sub", "iss", "aud", "iat", "exp"]},
            )
        except jwt.ExpiredSignatureError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="JWT has expired.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except jwt.MissingRequiredClaimError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail=f"JWT is missing the required {exc.claim} claim.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc
        except jwt.InvalidTokenError as exc:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid bearer token.",
                headers={"WWW-Authenticate": "Bearer"},
            ) from exc

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/token")
    def token(
        grant_type: str | None = Form(None),
        client_id: str | None = Form(None),
        client_secret: str | None = Form(None),
    ) -> dict[str, object]:
        if grant_type != "client_credentials":
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported grant_type.",
            )

        valid_client_id = secrets.compare_digest(client_id or "", auth_config.client_id)
        valid_client_secret = secrets.compare_digest(client_secret or "", auth_config.client_secret)
        if not (valid_client_id and valid_client_secret):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid client credentials.",
                headers={"WWW-Authenticate": "Bearer"},
            )

        return issue_access_token()

    @app.post("/score", dependencies=[Depends(require_jwt)])
    def score(request: ScoreRequest) -> dict[str, object]:
        return scorer.score(request.cmd, request.args).to_dict()

    return app


def _resolve_model_dir(model_dir: Path | str | None = None) -> Path | str:
    if model_dir is not None:
        return model_dir
    load_dotenv()
    return os.environ.get("SCORING_AGENT_MODEL_DIR", "agent_models/current")


def _resolve_auth_config() -> AuthConfig:
    load_dotenv()
    return AuthConfig(
        jwt_secret=_required_env("SCORING_AGENT_JWT_SECRET"),
        client_id=_required_env("SCORING_AGENT_CLIENT_ID"),
        client_secret=_required_env("SCORING_AGENT_CLIENT_SECRET"),
        issuer=_required_env("SCORING_AGENT_TOKEN_ISSUER"),
        audience=_required_env("SCORING_AGENT_TOKEN_AUDIENCE"),
        access_token_minutes=_access_token_minutes(),
    )


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"{name} must be set to protect /score.")
    return value


def _access_token_minutes() -> int:
    raw_value = _required_env("SCORING_AGENT_ACCESS_TOKEN_MINUTES")
    try:
        minutes = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("SCORING_AGENT_ACCESS_TOKEN_MINUTES must be a positive integer.") from exc
    if minutes < 1:
        raise RuntimeError("SCORING_AGENT_ACCESS_TOKEN_MINUTES must be a positive integer.")
    return minutes


def main() -> None:
    """Run the scoring API with Uvicorn using environment configuration."""
    load_dotenv()
    try:
        import uvicorn
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError("Install uvicorn to run the scoring API.") from exc

    uvicorn.run(
        "scoring_agent.api:create_app",
        factory=True,
        host=_required_env("SCORING_AGENT_API_HOST"),
        port=_api_port(),
    )


def _api_port() -> int:
    raw_value = _required_env("SCORING_AGENT_API_PORT")
    try:
        port = int(raw_value)
    except ValueError as exc:
        raise RuntimeError("SCORING_AGENT_API_PORT must be an integer.") from exc
    if not 1 <= port <= 65535:
        raise RuntimeError("SCORING_AGENT_API_PORT must be between 1 and 65535.")
    return port


if __name__ == "__main__":
    main()
