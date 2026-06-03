"""Runtime scorer that loads the Consequence Pattern checkpoint and scores commands."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from scoring_agent.calibration import RiskCalibration
from scoring_agent.command_features import extract_command_features

MODEL_VERSION = "consequence-pattern-risk-v1"
DEFAULT_SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LOW_PATTERN_REASON = "Similar historical commands usually produced predictable outcomes."
MEDIUM_PATTERN_REASON = "Similar historical commands sometimes produced unexpected outcomes."
HIGH_PATTERN_REASON = "Similar historical commands often produced unexpected outcomes."


class OptionalInferenceDependencyError(RuntimeError):
    """Raised when runtime inference dependencies are unavailable."""


class MissingModelArtifactError(FileNotFoundError):
    """Raised when a required model artifact is missing."""


@dataclass(frozen=True)
class CommandRiskResult:
    risk_score: float
    risk_level: str
    reasons: list[str]
    model_version: str = MODEL_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "risk_score": self.risk_score,
            "risk_level": self.risk_level,
            "reasons": self.reasons,
            "model_version": self.model_version,
        }


def _require_inference_deps():
    try:
        import torch
        from scoring_agent.models.encoders import EncoderConfig
        from scoring_agent.models.consequence_pattern_model import ConsequencePatternModel
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError(
            "Install torch and torch-geometric to run consequence pattern inference."
        ) from exc
    return torch, EncoderConfig, ConsequencePatternModel


def _require_sentence_transformer():
    try:
        from sentence_transformers import SentenceTransformer
    except ModuleNotFoundError as exc:  # pragma: no cover - deployment dependency.
        raise OptionalInferenceDependencyError("Install sentence-transformers to embed commands.") from exc
    return SentenceTransformer


def _load_checkpoint(torch, checkpoint_path: Path, device):
    try:
        return torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # pragma: no cover - older torch versions.
        return torch.load(checkpoint_path, map_location=device)


def _require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise MissingModelArtifactError(f"Missing {label}: {path}")


class CommandRiskScorer:
    """Score `{cmd, args?}` requests from the trained Consequence Pattern checkpoint."""

    def __init__(
        self,
        checkpoint_path: Path | str,
        config_path: Path | str,
        calibration_path: Path | str,
        *,
        device: str | None = None,
        sentence_model: str | None = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.config_path = Path(config_path)
        self.calibration_path = Path(calibration_path)
        _require_file(self.checkpoint_path, "Consequence Pattern checkpoint")
        _require_file(self.config_path, "Consequence Pattern config")
        _require_file(self.calibration_path, "risk calibration")

        self.config_payload = json.loads(self.config_path.read_text(encoding="utf-8"))
        self.model_version = str(self.config_payload.get("model_version", MODEL_VERSION))
        self.sentence_model_name = sentence_model or str(
            self.config_payload.get("sentence_model", DEFAULT_SENTENCE_MODEL)
        )
        self._sentence_model = None

        self.torch, EncoderConfig, ConsequencePatternModel = _require_inference_deps()
        from scoring_agent.models.encoders import OptionalModelDependencyError

        self.device = self.torch.device(device or ("cuda" if self.torch.cuda.is_available() else "cpu"))
        config = EncoderConfig(**self.config_payload["encoder_config"])
        try:
            self.model = ConsequencePatternModel(config).to(self.device)
        except OptionalModelDependencyError as exc:
            raise OptionalInferenceDependencyError(str(exc)) from exc
        checkpoint = _load_checkpoint(self.torch, self.checkpoint_path, self.device)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.eval()
        self.calibration = RiskCalibration.from_file(self.calibration_path)

    @classmethod
    def from_model_dir(
        cls,
        model_dir: Path | str = "agent_models/current",
        *,
        checkpoint_name: str = "consequence_pattern_best.pt",
        config_name: str = "consequence_pattern_config.json",
        calibration_name: str = "risk_calibration.json",
        device: str | None = None,
        sentence_model: str | None = None,
    ) -> "CommandRiskScorer":
        model_dir = Path(model_dir)
        return cls(
            checkpoint_path=model_dir / checkpoint_name,
            config_path=model_dir / config_name,
            calibration_path=model_dir / calibration_name,
            device=device,
            sentence_model=sentence_model,
        )

    def score(self, cmd: str, args: list[str] | None = None) -> CommandRiskResult:
        command_features = extract_command_features(cmd, args)
        embedding = self.embed_command_text(command_features.command_text)
        input_tensor = self.torch.tensor(
            [command_features.feature_vector],
            dtype=self.torch.float32,
            device=self.device,
        )
        command_tensor = self.torch.tensor([embedding], dtype=self.torch.float32, device=self.device)

        with self.torch.no_grad():
            outputs = self.model.score_command(input_tensor, command_tensor)
            risk_probability = float(self.torch.sigmoid(outputs["risk_logit"])[0].detach().cpu())

        scored = self.calibration.score_probability(risk_probability)
        return CommandRiskResult(
            risk_score=float(scored["risk_score"]),
            risk_level=str(scored["risk_level"]),
            reasons=self._reasons(str(scored["risk_level"])),
            model_version=self.model_version,
        )

    def embed_command_text(self, command_text: str) -> list[float]:
        if self._sentence_model is None:
            sentence_transformer_cls = _require_sentence_transformer()
            self._sentence_model = sentence_transformer_cls(self.sentence_model_name)
        vector = self._sentence_model.encode([command_text], show_progress_bar=False)[0]
        return [float(value) for value in vector]

    def _reasons(self, risk_level: str) -> list[str]:
        if risk_level == "high":
            return [HIGH_PATTERN_REASON]
        if risk_level == "medium":
            return [MEDIUM_PATTERN_REASON]
        return [LOW_PATTERN_REASON]
