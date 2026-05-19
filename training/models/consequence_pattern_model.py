"""Consequence Pattern Model with command-only risk scoring branch."""

from __future__ import annotations

import copy

try:  # pragma: no cover - exercised in Colab.
    import torch
    from torch import nn
    import torch.nn.functional as F
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None
    F = None

from training.models.encoders import (
    EncoderConfig,
    InputEncoder,
    OptionalModelDependencyError,
    OutputEncoder,
    ScriptEncoder,
)
from training.models.predictor import CommandRiskHead, ContextFusion, OutputPredictor


def _require_torch() -> None:
    if torch is None or nn is None or F is None:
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

        def forward(self, input_features, script_graph, output_features, command_embedding):
            input_embedding = self.input_encoder(input_features, command_embedding)
            script_embedding = self.script_encoder(script_graph)
            context_embedding = self.context_fusion(input_embedding, script_embedding)
            predicted_output = self.predictor(context_embedding)
            with torch.no_grad():
                target_output = self.target_output_encoder(output_features)

            per_row_error = F.mse_loss(predicted_output, target_output.detach(), reduction="none").mean(dim=1)
            consequence_prediction_loss = per_row_error.mean()
            risk_outputs = self.command_risk_head(input_embedding)
            return {
                "loss": consequence_prediction_loss,
                "consequence_prediction_loss": consequence_prediction_loss,
                "prediction_error": per_row_error,
                "predicted_output": predicted_output,
                "target_output": target_output,
                "context_embedding": context_embedding,
                "input_embedding": input_embedding,
                "risk_logit": risk_outputs["risk_logit"],
            }

        def score_command(self, input_features, command_embedding):
            input_embedding = self.input_encoder(input_features, command_embedding)
            return self.command_risk_head(input_embedding)

        @torch.no_grad()
        def update_target_encoder(self, momentum: float = 0.99) -> None:
            for online, target in zip(
                self.output_encoder.parameters(),
                self.target_output_encoder.parameters(),
                strict=True,
            ):
                target.data.mul_(momentum).add_(online.data, alpha=1.0 - momentum)


else:

    class ConsequencePatternModel:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()

        def forward(self, *_args, **_kwargs):
            _require_torch()

        def score_command(self, *_args, **_kwargs):
            _require_torch()
