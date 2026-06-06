"""FastAPI app factory for command-only risk scoring."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

try:
    from pydantic import BaseModel, Field
except ModuleNotFoundError:  # pragma: no cover - deployment dependency checked in create_app.
    BaseModel = object
    Field = None

from scoring_agent.model import CommandRiskScorer, OptionalInferenceDependencyError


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
        from fastapi import Depends, FastAPI, HTTPException, status
        from fastapi.security import HTTPBearer
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError("Install fastapi, pydantic, and PyJWT to run the scoring API.") from exc

    app = FastAPI(title="Scoring Agent", version="1.0.0")
    resolved_model_dir = _resolve_model_dir(model_dir)
    jwt_secret = _resolve_jwt_secret()
    bearer_scheme = HTTPBearer(auto_error=False)
    scorer = CommandRiskScorer.from_model_dir(resolved_model_dir)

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
                jwt_secret,
                algorithms=["HS256"],
                options={"require": ["exp"]},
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
                detail="JWT is missing the required exp claim.",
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

    @app.post("/score", dependencies=[Depends(require_jwt)])
    def score(request: ScoreRequest) -> dict[str, object]:
        return scorer.score(request.cmd, request.args).to_dict()

    return app


def _resolve_model_dir(model_dir: Path | str | None = None) -> Path | str:
    if model_dir is not None:
        return model_dir
    load_dotenv()
    return os.environ.get("SCORING_AGENT_MODEL_DIR", "agent_models/current")


def _resolve_jwt_secret() -> str:
    load_dotenv()
    jwt_secret = os.environ.get("SCORING_AGENT_JWT_SECRET", "").strip()
    if not jwt_secret:
        raise RuntimeError("SCORING_AGENT_JWT_SECRET must be set to protect /score.")
    return jwt_secret
