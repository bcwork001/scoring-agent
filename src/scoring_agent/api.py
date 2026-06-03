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
        from fastapi import FastAPI
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError("Install fastapi and pydantic to run the scoring API.") from exc

    app = FastAPI(title="Scoring Agent", version="1.0.0")
    resolved_model_dir = _resolve_model_dir(model_dir)
    scorer = CommandRiskScorer.from_model_dir(resolved_model_dir)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/score")
    def score(request: ScoreRequest) -> dict[str, object]:
        return scorer.score(request.cmd, request.args).to_dict()

    return app


def _resolve_model_dir(model_dir: Path | str | None = None) -> Path | str:
    if model_dir is not None:
        return model_dir
    load_dotenv()
    return os.environ.get("SCORING_AGENT_MODEL_DIR", "agent_models/current")
