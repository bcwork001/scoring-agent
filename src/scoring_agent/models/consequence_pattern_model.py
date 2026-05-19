"""Consequence Pattern Model with command-only risk scoring branch."""

from __future__ import annotations

import copy

try:  # pragma: no cover - exercised in API runtime.
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None

from scoring_agent.models.encoders import (
    EncoderConfig,
    InputEncoder,
    OptionalModelDependencyError,
    OutputEncoder,
    ScriptEncoder,
)
from scoring_agent.models.predictor import CommandRiskHead, ContextFusion, OutputPredictor


def _require_torch() -> None:
    if torch is None or nn is None:
        raise OptionalModelDependencyError("PyTorch is required for consequence pattern model execution.")


if torch is not None and nn is not None:

    class ConsequencePatternModel(nn.Module):
        """Train on historical executions, infer risk from the command branch."""

        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.config = config
            self.input_encoder = InputEncoder(config)
            self.script_encoder = ScriptEncoder(config)
            self.output_encoder = OutputEncoder(config)
            self.target_output_encoder = copy.deepcopy(self.output_encoder)
            self.context_fusion = ContextFusion(config)
            self.predictor = OutputPredictor(config)
            self.command_risk_head = CommandRiskHead(config)
            for param in self.target_output_encoder.parameters():
                param.requires_grad = False

        def score_command(self, input_features, command_embedding):
            input_embedding = self.input_encoder(input_features, command_embedding)
            return self.command_risk_head(input_embedding)


else:

    class ConsequencePatternModel:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()

        def score_command(self, *_args, **_kwargs):
            _require_torch()
