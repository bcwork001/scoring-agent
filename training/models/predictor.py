"""Prediction heads for self-contained Consequence Pattern training."""

from __future__ import annotations

try:  # pragma: no cover - exercised in Colab.
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None

from training.models.encoders import EncoderConfig, OptionalModelDependencyError


def _require_torch() -> None:
    if torch is None or nn is None:
        raise OptionalModelDependencyError("PyTorch is required for consequence pattern model execution.")


if torch is not None and nn is not None:

    class ContextFusion(nn.Module):
        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(config.embedding_dim * 2, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, config.embedding_dim),
            )

        def forward(self, input_embedding, script_embedding):
            return self.net(torch.cat([input_embedding, script_embedding], dim=-1))


    class OutputPredictor(nn.Module):
        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(config.embedding_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, config.embedding_dim),
            )

        def forward(self, context_embedding):
            return self.net(context_embedding)


    class CommandRiskHead(nn.Module):
        """Predict consequence surprise risk from command-side embeddings."""

        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(config.embedding_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim),
            )
            self.risk_head = nn.Linear(config.hidden_dim, 1)

        def forward(self, input_embedding):
            hidden = self.shared(input_embedding)
            return {
                "risk_logit": self.risk_head(hidden).squeeze(-1),
            }

else:

    class ContextFusion:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()


    class OutputPredictor:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()


    class CommandRiskHead:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()
