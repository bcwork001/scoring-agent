"""Neural encoders for consequence pattern prediction and command risk scoring."""

from __future__ import annotations

from dataclasses import dataclass

try:  # pragma: no cover - exercised in Colab/API runtime.
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover
    torch = None
    nn = None

try:  # pragma: no cover
    from torch_geometric.nn import GATConv, global_mean_pool
except ModuleNotFoundError:  # pragma: no cover
    GATConv = None
    global_mean_pool = None


class OptionalModelDependencyError(RuntimeError):
    """Raised when model dependencies are unavailable."""


def _require_torch() -> None:
    if torch is None or nn is None:
        raise OptionalModelDependencyError("PyTorch is required for consequence pattern model execution.")


def _require_pyg() -> None:
    _require_torch()
    if GATConv is None or global_mean_pool is None:
        raise OptionalModelDependencyError("torch-geometric is required for script graph encoding.")


@dataclass(frozen=True)
class EncoderConfig:
    """Shared model dimensions."""

    input_feature_dim: int = 19
    script_node_feature_dim: int = 16
    output_feature_dim: int = 25
    command_embedding_dim: int = 384
    hidden_dim: int = 256
    embedding_dim: int = 128
    use_command_embedding: bool = True


if torch is not None and nn is not None:

    class InputEncoder(nn.Module):
        """Encode command features plus optional command text embedding."""

        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            in_dim = config.input_feature_dim
            if config.use_command_embedding:
                in_dim += config.command_embedding_dim
            self.use_command_embedding = config.use_command_embedding
            self.net = nn.Sequential(
                nn.Linear(in_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, config.embedding_dim),
            )

        def forward(self, features, command_embedding=None):
            if self.use_command_embedding:
                if command_embedding is None:
                    raise ValueError("command_embedding is required when use_command_embedding=True")
                features = torch.cat([features, command_embedding], dim=-1)
            return self.net(features)


    class OutputEncoder(nn.Module):
        """Encode deterministic output/consequence features."""

        def __init__(self, config: EncoderConfig) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(config.output_feature_dim, config.hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, config.embedding_dim),
            )

        def forward(self, features):
            return self.net(features)


    class ScriptEncoder(nn.Module):
        """Encode script program graphs with a small GAT stack."""

        def __init__(self, config: EncoderConfig, heads: int = 4) -> None:
            _require_pyg()
            super().__init__()
            self.conv1 = GATConv(config.script_node_feature_dim, config.hidden_dim // heads, heads=heads)
            self.conv2 = GATConv(config.hidden_dim, config.hidden_dim // heads, heads=heads)
            self.conv3 = GATConv(config.hidden_dim, config.embedding_dim, heads=1)
            self.act = nn.ReLU()

        def forward(self, graph_batch):
            x, edge_index, batch = graph_batch.x, graph_batch.edge_index, graph_batch.batch
            x = self.act(self.conv1(x, edge_index))
            x = self.act(self.conv2(x, edge_index))
            x = self.conv3(x, edge_index)
            return global_mean_pool(x, batch)

else:

    class InputEncoder:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()


    class OutputEncoder:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_torch()


    class ScriptEncoder:  # pragma: no cover
        def __init__(self, *_args, **_kwargs) -> None:
            _require_pyg()
