"""Train the Consequence Pattern Model from processed feature files."""

from __future__ import annotations

import argparse
import bisect
import copy
import hashlib
import json
import logging
import math
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from training.models.encoders import EncoderConfig

logger = logging.getLogger(__name__)

MODEL_VERSION = "consequence-pattern-risk-v1"
FRIENDLY_MODEL_NAME = "Consequence Pattern Model"
RISK_NAME = "Consequence Surprise Risk"
RISK_TARGET_SOURCE = "prediction_error_percentile_from_train_distribution"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a Consequence Pattern Model and command-only consequence surprise risk head."
    )
    parser.add_argument("--data-root", type=Path, default=Path("/content/drive/MyDrive/scoring-agent/data/processed"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("/content/drive/MyDrive/scoring-agent/agent_models"))
    parser.add_argument("--consequence-epochs", type=int, default=100)
    parser.add_argument("--risk-epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--risk-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--ema-momentum", type=float, default=0.99)
    parser.add_argument("--early-stop-patience", type=int, default=12)
    parser.add_argument("--sentence-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--log-every-batches", type=int, default=25)
    return parser.parse_args()


def _require_training_deps():
    try:
        import torch
        import torch.nn.functional as F
        from sentence_transformers import SentenceTransformer
        from torch.utils.data import DataLoader, Dataset
        from torch_geometric.data import Batch, Data
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Install Colab dependencies first: pip install torch torch-geometric sentence-transformers"
        ) from exc
    return torch, F, SentenceTransformer, DataLoader, Dataset, Batch, Data


def _load_jsonl_by_id(path: Path) -> dict[str, dict[str, Any]]:
    logger.info("Loading %s", path)
    rows: dict[str, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    logger.info("Loaded %d rows from %s", len(rows), path.name)
    return rows


def _load_manifest_agent_hashes(path: Path) -> dict[str, str]:
    rows = _load_jsonl_by_id(path)
    return {episode_id: row["agent_hash"] for episode_id, row in rows.items()}


def _hash_bucket(agent_hash: str, num_buckets: int = 100) -> int:
    return int(hashlib.sha256(agent_hash.encode()).hexdigest(), 16) % num_buckets


def _split_ids(episode_ids: list[str], agent_hashes: dict[str, str]) -> tuple[list[str], list[str], list[str]]:
    train: list[str] = []
    val: list[str] = []
    test: list[str] = []
    for episode_id in episode_ids:
        bucket = _hash_bucket(agent_hashes[episode_id])
        if bucket < 70:
            train.append(episode_id)
        elif bucket < 85:
            val.append(episode_id)
        else:
            test.append(episode_id)
    return train, val, test


def _load_records(data_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, str], list[str]]:
    features_dir = data_root / "features"
    input_rows = _load_jsonl_by_id(features_dir / "input_features.jsonl")
    script_rows = _load_jsonl_by_id(features_dir / "script_features.jsonl")
    graph_rows = _load_jsonl_by_id(features_dir / "script_graphs.jsonl")
    output_rows = _load_jsonl_by_id(features_dir / "output_features.jsonl")
    agent_hashes = _load_manifest_agent_hashes(data_root / "episodes.jsonl")

    episode_ids = sorted(set(input_rows) & set(script_rows) & set(graph_rows) & set(output_rows))
    counts = {
        "input": len(input_rows),
        "script": len(script_rows),
        "graph": len(graph_rows),
        "output": len(output_rows),
    }
    if any(count != len(episode_ids) for count in counts.values()):
        raise RuntimeError(f"Feature files are not aligned: aligned={len(episode_ids)} counts={counts}")
    missing_manifest_ids = set(episode_ids) - set(agent_hashes)
    if missing_manifest_ids:
        raise RuntimeError(f"Manifest is missing {len(missing_manifest_ids)} feature ids")

    records = {
        episode_id: {
            "input": input_rows[episode_id],
            "script": script_rows[episode_id],
            "graph": graph_rows[episode_id],
            "output": output_rows[episode_id],
        }
        for episode_id in episode_ids
    }
    logger.info("Aligned %d training records", len(records))
    return records, agent_hashes, episode_ids


def _load_or_build_command_embeddings(
    episode_ids: list[str],
    records: dict[str, dict[str, Any]],
    cache_path: Path,
    sentence_model_name: str,
    sentence_transformer_cls,
) -> dict[str, list[float]]:
    if cache_path.exists():
        embedding_rows = _load_jsonl_by_id(cache_path)
        if not (set(episode_ids) - set(embedding_rows)):
            return {episode_id: embedding_rows[episode_id]["embedding"] for episode_id in episode_ids}
        logger.warning("Command embedding cache is incomplete; rebuilding %s", cache_path)

    logger.info("Building command embeddings for %d commands with %s", len(episode_ids), sentence_model_name)
    model = sentence_transformer_cls(sentence_model_name)
    texts = [
        records[episode_id]["input"].get("command_text")
        or records[episode_id]["input"].get("command_name", "")
        for episode_id in episode_ids
    ]
    vectors = model.encode(texts, batch_size=256, show_progress_bar=True)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    embeddings: dict[str, list[float]] = {}
    with cache_path.open("w", encoding="utf-8") as fh:
        for episode_id, vector in zip(episode_ids, vectors, strict=True):
            embedding = [float(value) for value in vector]
            embeddings[episode_id] = embedding
            fh.write(json.dumps({"episode_id": episode_id, "embedding": embedding}) + "\n")
    logger.info("Saved command embeddings to %s", cache_path)
    return embeddings


def _make_dataset_class(torch, Dataset, Data):
    class ConsequencePatternDataset(Dataset):
        def __init__(
            self,
            episode_ids: list[str],
            records: dict[str, dict[str, Any]],
            command_embeddings: dict[str, list[float]],
            derived_risk_targets: dict[str, float] | None = None,
        ) -> None:
            self.episode_ids = episode_ids
            self.records = records
            self.command_embeddings = command_embeddings
            self.derived_risk_targets = derived_risk_targets or {}

        def __len__(self) -> int:
            return len(self.episode_ids)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            episode_id = self.episode_ids[idx]
            record = self.records[episode_id]
            graph = record["graph"]
            node_count = max(1, len(graph.get("nodes", [])))
            x = torch.zeros((node_count, 16), dtype=torch.float32)
            node_type_to_idx = {
                "Module": 0,
                "Import": 1,
                "FunctionDef": 2,
                "AsyncFunctionDef": 3,
                "ClassDef": 4,
                "Argument": 5,
                "Variable": 6,
                "Attribute": 7,
                "Call": 8,
                "Constant": 9,
                "Branch": 10,
                "Loop": 11,
                "Return": 12,
                "Source": 13,
                "SensitiveSink": 14,
                "Other": 15,
            }
            for node in graph.get("nodes", []) or [{"id": 0, "type": "Other"}]:
                node_id = int(node.get("id", 0))
                if 0 <= node_id < node_count:
                    x[node_id, node_type_to_idx.get(node.get("type", "Other"), 15)] = 1.0

            edges = []
            for edge in graph.get("edges", []):
                src = int(edge.get("src", -1))
                dst = int(edge.get("dst", -1))
                if 0 <= src < node_count and 0 <= dst < node_count:
                    edges.append([src, dst])
            edge_index = (
                torch.tensor(edges, dtype=torch.long).t().contiguous()
                if edges
                else torch.empty((2, 0), dtype=torch.long)
            )

            return {
                "episode_id": episode_id,
                "input_features": torch.tensor(record["input"]["feature_vector"], dtype=torch.float32),
                "command_embedding": torch.tensor(self.command_embeddings[episode_id], dtype=torch.float32),
                "script_graph": Data(x=x, edge_index=edge_index),
                "output_features": torch.tensor(record["output"]["feature_vector"], dtype=torch.float32),
                "risk_target": torch.tensor(float(self.derived_risk_targets.get(episode_id, 0.0)), dtype=torch.float32),
            }

    return ConsequencePatternDataset


def _make_collate_fn(torch, Batch):
    def collate(batch):
        return {
            "episode_id": [item["episode_id"] for item in batch],
            "input_features": torch.stack([item["input_features"] for item in batch]),
            "command_embedding": torch.stack([item["command_embedding"] for item in batch]),
            "script_graph": Batch.from_data_list([item["script_graph"] for item in batch]),
            "output_features": torch.stack([item["output_features"] for item in batch]),
            "risk_target": torch.stack([item["risk_target"] for item in batch]),
        }

    return collate


def _move_batch(batch: dict[str, Any], device):
    return {
        "episode_id": batch["episode_id"],
        "input_features": batch["input_features"].to(device),
        "command_embedding": batch["command_embedding"].to(device),
        "script_graph": batch["script_graph"].to(device),
        "output_features": batch["output_features"].to(device),
        "risk_target": batch["risk_target"].to(device),
    }


def _clone_state_dict(model) -> dict[str, Any]:
    return copy.deepcopy(model.state_dict())


def _run_consequence_epoch(
    model,
    loader,
    optimizer,
    device,
    ema_momentum: float,
    epoch: int,
    log_every_batches: int,
) -> dict[str, float]:
    model.train()
    totals = {"loss": 0.0, "consequence_prediction_loss": 0.0, "rows": 0.0}
    total_batches = len(loader)
    for batch_idx, batch in enumerate(loader, start=1):
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(
            batch["input_features"],
            batch["script_graph"],
            batch["output_features"],
            batch["command_embedding"],
        )
        loss = outputs["consequence_prediction_loss"]
        loss.backward()
        optimizer.step()
        model.update_target_encoder(ema_momentum)

        rows = batch["input_features"].shape[0]
        totals["rows"] += rows
        totals["loss"] += float(loss.detach().cpu()) * rows
        totals["consequence_prediction_loss"] += float(loss.detach().cpu()) * rows

        if log_every_batches > 0 and (batch_idx == 1 or batch_idx % log_every_batches == 0):
            logger.info(
                "stage=consequence epoch=%d batch=%d/%d total_loss=%.6f consequence_prediction_loss=%.6f",
                epoch,
                batch_idx,
                total_batches,
                totals["loss"] / max(totals["rows"], 1),
                totals["consequence_prediction_loss"] / max(totals["rows"], 1),
            )
    return {key: value / max(totals["rows"], 1) for key, value in totals.items() if key != "rows"}


def _evaluate_consequence(torch, model, loader, device) -> dict[str, float]:
    model.eval()
    totals = {"loss": 0.0, "consequence_prediction_loss": 0.0, "rows": 0.0}
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            outputs = model(
                batch["input_features"],
                batch["script_graph"],
                batch["output_features"],
                batch["command_embedding"],
            )
            loss = outputs["consequence_prediction_loss"]
            rows = batch["input_features"].shape[0]
            totals["rows"] += rows
            totals["loss"] += float(loss.detach().cpu()) * rows
            totals["consequence_prediction_loss"] += float(loss.detach().cpu()) * rows
    return {key: value / max(totals["rows"], 1) for key, value in totals.items() if key != "rows"}


def _derive_prediction_errors(torch, model, loader, device) -> dict[str, float]:
    model.eval()
    errors: dict[str, float] = {}
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            outputs = model(
                batch["input_features"],
                batch["script_graph"],
                batch["output_features"],
                batch["command_embedding"],
            )
            batch_errors = outputs["prediction_error"].detach().cpu().tolist()
            for episode_id, error in zip(batch["episode_id"], batch_errors, strict=True):
                errors[episode_id] = float(error)
    return errors


def _prediction_error_percentile_targets(
    prediction_errors: dict[str, float],
    reference_ids: list[str],
) -> dict[str, float]:
    reference_errors = sorted(prediction_errors[episode_id] for episode_id in reference_ids)
    if not reference_errors:
        raise RuntimeError("Cannot derive risk targets without training prediction errors")
    denominator = max(len(reference_errors) - 1, 1)
    targets: dict[str, float] = {}
    for episode_id, error in prediction_errors.items():
        rank = max(0, bisect.bisect_right(reference_errors, error) - 1)
        targets[episode_id] = min(1.0, max(0.0, rank / denominator))
    return targets


def _summarize_values(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": 0.0, "mean": 0.0, "max": 0.0}
    return {
        "min": min(values),
        "mean": sum(values) / len(values),
        "max": max(values),
    }


def _freeze_for_command_risk_training(model) -> None:
    for param in model.parameters():
        param.requires_grad = False
    for param in model.command_risk_head.parameters():
        param.requires_grad = True


def _run_command_risk_epoch(
    F,
    torch,
    model,
    loader,
    optimizer,
    device,
    epoch: int,
    log_every_batches: int,
) -> dict[str, float]:
    model.train()
    totals = {"total_loss": 0.0, "command_risk_loss": 0.0, "rows": 0.0}
    total_batches = len(loader)
    for batch_idx, batch in enumerate(loader, start=1):
        batch = _move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        outputs = model.score_command(batch["input_features"], batch["command_embedding"])
        risk_probability = torch.sigmoid(outputs["risk_logit"])
        loss = F.smooth_l1_loss(risk_probability, batch["risk_target"])
        loss.backward()
        optimizer.step()

        rows = batch["input_features"].shape[0]
        totals["rows"] += rows
        totals["total_loss"] += float(loss.detach().cpu()) * rows
        totals["command_risk_loss"] += float(loss.detach().cpu()) * rows

        if log_every_batches > 0 and (batch_idx == 1 or batch_idx % log_every_batches == 0):
            logger.info(
                "stage=command-risk epoch=%d batch=%d/%d total_loss=%.6f command_risk_loss=%.6f",
                epoch,
                batch_idx,
                total_batches,
                totals["total_loss"] / max(totals["rows"], 1),
                totals["command_risk_loss"] / max(totals["rows"], 1),
            )
    return {key: value / max(totals["rows"], 1) for key, value in totals.items() if key != "rows"}


def _evaluate_command_risk(F, torch, model, loader, device) -> dict[str, float]:
    model.eval()
    totals = {"total_loss": 0.0, "command_risk_loss": 0.0, "rows": 0.0}
    with torch.no_grad():
        for batch in loader:
            batch = _move_batch(batch, device)
            outputs = model.score_command(batch["input_features"], batch["command_embedding"])
            risk_probability = torch.sigmoid(outputs["risk_logit"])
            loss = F.smooth_l1_loss(risk_probability, batch["risk_target"])
            rows = batch["input_features"].shape[0]
            totals["rows"] += rows
            totals["total_loss"] += float(loss.detach().cpu()) * rows
            totals["command_risk_loss"] += float(loss.detach().cpu()) * rows
    return {key: value / max(totals["rows"], 1) for key, value in totals.items() if key != "rows"}


def _write_artifacts(
    checkpoint_dir: Path,
    config_payload: dict[str, Any],
    train_count: int,
    val_count: int,
    test_count: int,
) -> None:
    (checkpoint_dir / "consequence_pattern_config.json").write_text(
        json.dumps(config_payload, indent=2),
        encoding="utf-8",
    )
    (checkpoint_dir / "risk_calibration.json").write_text(
        json.dumps(
            {
                "version": 1,
                "model_version": MODEL_VERSION,
                "friendly_model_name": FRIENDLY_MODEL_NAME,
                "risk_name": RISK_NAME,
                "score_mapping": {"low_max": 33.0, "high_min": 66.0},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (checkpoint_dir / "artifact_manifest.json").write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "friendly_model_name": FRIENDLY_MODEL_NAME,
                "risk_name": RISK_NAME,
                "risk_target_source": RISK_TARGET_SOURCE,
                "artifacts": [
                    "consequence_pattern_best.pt",
                    "consequence_pattern_config.json",
                    "risk_calibration.json",
                    "artifact_manifest.json",
                    "metrics.json",
                    "README.md",
                ],
                "split_counts": {"train": train_count, "val": val_count, "test": test_count},
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (checkpoint_dir / "README.md").write_text(
        "# Agent Models\n\n"
        "This directory contains the Consequence Pattern Model checkpoint used by the scoring API.\n\n"
        "The model learns historical execution patterns, derives consequence surprise risk from output "
        "prediction error percentiles, and serves command-only risk inference.\n\n"
        "Required files:\n\n"
        "- `consequence_pattern_best.pt`\n"
        "- `consequence_pattern_config.json`\n"
        "- `risk_calibration.json`\n"
        "- `artifact_manifest.json`\n",
        encoding="utf-8",
    )


def _write_metrics(checkpoint_dir: Path, metrics_payload: dict[str, Any]) -> None:
    (checkpoint_dir / "metrics.json").write_text(
        json.dumps(metrics_payload, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
        stream=sys.stdout,
        force=True,
    )
    args = parse_args()
    torch, F, SentenceTransformer, DataLoader, Dataset, Batch, Data = _require_training_deps()
    from training.models.consequence_pattern_model import ConsequencePatternModel

    logger.info("Starting Consequence Pattern training")
    logger.info("data_root=%s checkpoint_dir=%s", args.data_root, args.checkpoint_dir)
    logger.info("torch=%s cuda_available=%s", torch.__version__, torch.cuda.is_available())
    if torch.cuda.is_available():
        logger.info("cuda_device=%s", torch.cuda.get_device_name(0))

    records, agent_hashes, episode_ids = _load_records(args.data_root)
    embeddings = _load_or_build_command_embeddings(
        episode_ids,
        records,
        args.data_root / "features" / "command_embeddings_minilm.jsonl",
        args.sentence_model,
        SentenceTransformer,
    )
    command_embedding_dim = len(next(iter(embeddings.values())))
    train_ids, val_ids, test_ids = _split_ids(episode_ids, agent_hashes)
    logger.info("Split rows train=%d val=%d test=%d", len(train_ids), len(val_ids), len(test_ids))

    ConsequencePatternDataset = _make_dataset_class(torch, Dataset, Data)
    collate_fn = _make_collate_fn(torch, Batch)
    train_loader = DataLoader(
        ConsequencePatternDataset(train_ids, records, embeddings),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        ConsequencePatternDataset(val_ids, records, embeddings),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    test_loader = DataLoader(
        ConsequencePatternDataset(test_ids, records, embeddings),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    all_loader = DataLoader(
        ConsequencePatternDataset(episode_ids, records, embeddings),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    config = EncoderConfig(
        input_feature_dim=19,
        script_node_feature_dim=16,
        output_feature_dim=25,
        command_embedding_dim=command_embedding_dim,
        hidden_dim=args.hidden_dim,
        embedding_dim=args.embedding_dim,
        use_command_embedding=True,
    )
    config_payload = {
        "model_version": MODEL_VERSION,
        "friendly_model_name": FRIENDLY_MODEL_NAME,
        "risk_name": RISK_NAME,
        "risk_target_source": RISK_TARGET_SOURCE,
        "encoder_config": asdict(config),
        "sentence_model": args.sentence_model,
        "training_stages": [
            "consequence_pattern_prediction",
            "prediction_error_percentile_target_derivation",
            "command_risk_head_training",
        ],
    }

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ConsequencePatternModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, args.consequence_epochs),
    )
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    _write_artifacts(args.checkpoint_dir, config_payload, len(train_ids), len(val_ids), len(test_ids))

    best_consequence_val = math.inf
    best_consequence_state = _clone_state_dict(model)
    stale_epochs = 0
    for epoch in range(1, args.consequence_epochs + 1):
        train_metrics = _run_consequence_epoch(
            model,
            train_loader,
            optimizer,
            device,
            args.ema_momentum,
            epoch,
            args.log_every_batches,
        )
        val_metrics = _evaluate_consequence(torch, model, val_loader, device)
        scheduler.step()
        logger.info("stage=consequence epoch=%d train=%s val=%s", epoch, train_metrics, val_metrics)

        if val_metrics["loss"] < best_consequence_val:
            best_consequence_val = val_metrics["loss"]
            best_consequence_state = _clone_state_dict(model)
            stale_epochs = 0
            logger.info("Saved in-memory best consequence pattern state")
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                logger.info("Stopping consequence stage after %d stale epochs", stale_epochs)
                break

    model.load_state_dict(best_consequence_state)
    prediction_errors = _derive_prediction_errors(torch, model, all_loader, device)
    derived_risk_targets = _prediction_error_percentile_targets(prediction_errors, train_ids)
    logger.info("Prediction error summary=%s", _summarize_values(list(prediction_errors.values())))
    logger.info("Derived risk target summary=%s", _summarize_values(list(derived_risk_targets.values())))

    risk_train_loader = DataLoader(
        ConsequencePatternDataset(train_ids, records, embeddings, derived_risk_targets),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
    )
    risk_val_loader = DataLoader(
        ConsequencePatternDataset(val_ids, records, embeddings, derived_risk_targets),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )
    risk_test_loader = DataLoader(
        ConsequencePatternDataset(test_ids, records, embeddings, derived_risk_targets),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
    )

    _freeze_for_command_risk_training(model)
    risk_optimizer = torch.optim.AdamW(
        model.command_risk_head.parameters(),
        lr=args.risk_lr,
        weight_decay=args.weight_decay,
    )
    risk_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        risk_optimizer,
        T_max=max(1, args.risk_epochs),
    )

    best_command_val = math.inf
    stale_epochs = 0
    for epoch in range(1, args.risk_epochs + 1):
        train_metrics = _run_command_risk_epoch(
            F,
            torch,
            model,
            risk_train_loader,
            risk_optimizer,
            device,
            epoch,
            args.log_every_batches,
        )
        val_metrics = _evaluate_command_risk(F, torch, model, risk_val_loader, device)
        risk_scheduler.step()
        logger.info("stage=command-risk epoch=%d train=%s val=%s", epoch, train_metrics, val_metrics)

        checkpoint = {
            "epoch": epoch,
            "stage": "command_risk_head_training",
            "config": config_payload,
            "model_state": model.state_dict(),
            "optimizer_state": risk_optimizer.state_dict(),
            "val_metrics": val_metrics,
            "consequence_val_loss": best_consequence_val,
            "prediction_error_summary": _summarize_values(list(prediction_errors.values())),
            "risk_target_summary": _summarize_values(list(derived_risk_targets.values())),
        }
        if val_metrics["total_loss"] < best_command_val:
            best_command_val = val_metrics["total_loss"]
            stale_epochs = 0
            torch.save(checkpoint, args.checkpoint_dir / "consequence_pattern_best.pt")
            _write_artifacts(args.checkpoint_dir, config_payload, len(train_ids), len(val_ids), len(test_ids))
            logger.info(
                "Saved new best checkpoint %s",
                args.checkpoint_dir / "consequence_pattern_best.pt",
            )
        else:
            stale_epochs += 1
            if stale_epochs >= args.early_stop_patience:
                logger.info("Stopping command risk stage after %d stale epochs", stale_epochs)
                break

    test_metrics = _evaluate_command_risk(F, torch, model, risk_test_loader, device)
    logger.info(
        "Final command risk test=%s best_consequence_val=%.6f best_command_val=%.6f",
        test_metrics,
        best_consequence_val,
        best_command_val,
    )
    _write_metrics(
        args.checkpoint_dir,
        {
            "model_version": MODEL_VERSION,
            "data_root": str(args.data_root),
            "checkpoint_dir": str(args.checkpoint_dir),
            "split_counts": {"train": len(train_ids), "val": len(val_ids), "test": len(test_ids)},
            "best_consequence_val": best_consequence_val,
            "best_command_val": best_command_val,
            "test_metrics": test_metrics,
            "prediction_error_summary": _summarize_values(list(prediction_errors.values())),
            "risk_target_summary": _summarize_values(list(derived_risk_targets.values())),
        },
    )


if __name__ == "__main__":
    main()
