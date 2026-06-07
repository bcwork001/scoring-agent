"""Prefect orchestration for ingestion, feature extraction, training, and promotion."""

from __future__ import annotations

import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv

from data_ingestion.main import run_ingestion
from data_ingestion.sftp_downloader import DownloadSummary
from feature_extraction.config import FEATURES_DIR, MANIFEST_PATH, PROGRESS_EVERY, RAW_DATA_ROOT
from feature_extraction.episode_discovery import discover_episodes, validate_manifest, write_manifest
from feature_extraction.pipeline import extract_all, validate_feature_files
from prefect import flow as prefect_flow
from prefect import get_run_logger
from prefect import task as prefect_task
from scoring_agent.model import CommandRiskScorer


logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REMOTE_SENTENCE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
REQUIRED_MODEL_ARTIFACTS = (
    "consequence_pattern_best.pt",
    "consequence_pattern_config.json",
    "risk_calibration.json",
    "artifact_manifest.json",
    "metrics.json",
)


@dataclass(frozen=True)
class PipelineConfig:
    """Filesystem and execution settings for one pipeline run."""

    project_root: Path
    training_backend: str
    model_production_dir: Path
    model_candidate_root: Path
    model_archive_root: Path
    dgx_training_image: str
    dgx_docker_gpus: str
    train_on_no_new_data: bool
    training_extra_args: tuple[str, ...]

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        load_dotenv()
        return cls(
            project_root=PROJECT_ROOT,
            training_backend=os.environ.get("TRAINING_BACKEND", "local_cpu").lower(),
            model_production_dir=_path_from_env("SCORING_AGENT_MODEL_DIR", "agent_models/current"),
            model_candidate_root=_path_from_env("MODEL_CANDIDATE_ROOT", "agent_models/candidates"),
            model_archive_root=_path_from_env("MODEL_ARCHIVE_ROOT", "agent_models/archive"),
            dgx_training_image=os.environ.get("DGX_TRAINING_IMAGE", "scoring-agent-training:dgx"),
            dgx_docker_gpus=os.environ.get("DGX_DOCKER_GPUS", "all"),
            train_on_no_new_data=_env_bool("TRAIN_ON_NO_NEW_DATA", default=False),
            training_extra_args=tuple(shlex.split(os.environ.get("TRAINING_EXTRA_ARGS", ""))),
        )


@prefect_task(name="ingest-sftp")
def ingest_sftp() -> dict[str, int]:
    """Run the existing SFTP ingestion code and return its summary."""
    summary = run_ingestion()
    if summary.failed_count > 0:
        raise RuntimeError(f"SFTP ingestion failed for {summary.failed_count} files")
    return asdict(summary)


@prefect_task(name="extract-features")
def extract_features() -> dict[str, Any]:
    """Run the existing feature extraction functions."""
    return run_feature_extraction()


@prefect_task(name="train-candidate-model")
def train_candidate_model(run_id: str) -> str:
    """Train a model candidate with the backend selected through `.env`."""
    run_logger = _get_pipeline_logger()
    config = PipelineConfig.from_env()
    candidate_dir = config.model_candidate_root / run_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    sentence_model = package_sentence_model_for_candidate(candidate_dir, config)

    if config.training_backend == "local_cpu":
        command = build_local_training_command(config, candidate_dir, sentence_model)
    elif config.training_backend == "dgx_docker":
        command = build_dgx_training_command(config, run_id, sentence_model)
    else:
        raise RuntimeError(f"Unsupported TRAINING_BACKEND: {config.training_backend}")

    run_logger.info("Starting training backend=%s candidate_dir=%s", config.training_backend, candidate_dir)
    _run_logged_subprocess(command, cwd=config.project_root, run_logger=run_logger)
    _rewrite_sentence_model_path(candidate_dir)
    run_logger.info("Training command finished candidate_dir=%s", candidate_dir)
    return str(candidate_dir)


@prefect_task(name="validate-candidate-model")
def validate_candidate_model_task(candidate_dir: str) -> dict[str, Any]:
    """Validate that a candidate model can be loaded and scored."""
    return validate_candidate_model(Path(candidate_dir))


@prefect_task(name="promote-candidate-model")
def promote_candidate_model_task(candidate_dir: str, run_id: str) -> dict[str, str | None]:
    """Promote a validated candidate model to the configured production path."""
    config = PipelineConfig.from_env()
    return promote_candidate_model(Path(candidate_dir), config, run_id)


@prefect_flow(name="scoring-agent-pipeline", log_prints=True)
def scoring_agent_pipeline(run_id: str | None = None, force_train: bool = False) -> dict[str, Any]:
    """Run the manual model refresh pipeline once."""
    return run_pipeline(
        run_id=run_id,
        force_train=force_train,
        ingest_fn=ingest_sftp,
        extract_fn=extract_features,
        train_fn=train_candidate_model,
        validate_fn=validate_candidate_model_task,
        promote_fn=promote_candidate_model_task,
    )


def run_pipeline(
    *,
    run_id: str | None = None,
    force_train: bool = False,
    ingest_fn: Callable[[], DownloadSummary | dict[str, int]],
    extract_fn: Callable[[], dict[str, Any]],
    train_fn: Callable[[str], str],
    validate_fn: Callable[[str], dict[str, Any]],
    promote_fn: Callable[[str, str], dict[str, str | None]],
) -> dict[str, Any]:
    """Run pipeline steps once, with injectable callables for tests."""
    load_dotenv()
    _configure_logging()
    config = PipelineConfig.from_env()
    run_logger = _get_pipeline_logger()
    resolved_run_id = run_id or _make_run_id()

    run_logger.info(
        "Starting scoring-agent pipeline run_id=%s backend=%s",
        resolved_run_id,
        config.training_backend,
    )
    run_logger.info("Step 1/5: ingest_sftp")
    ingestion_summary = _summary_to_dict(ingest_fn())
    run_logger.info(
        "Ingestion finished: downloaded=%s discovered=%s skipped=%s failed=%s",
        ingestion_summary["downloaded_count"],
        ingestion_summary["discovered_count"],
        ingestion_summary["skipped_count"],
        ingestion_summary["failed_count"],
    )
    should_train = force_train or config.train_on_no_new_data or ingestion_summary["downloaded_count"] > 0
    if not should_train:
        run_logger.info("No new SFTP files downloaded; skipping feature extraction and training")
        return {
            "status": "skipped",
            "reason": "no_new_files",
            "run_id": resolved_run_id,
            "ingestion": ingestion_summary,
        }

    run_logger.info("Step 2/5: extract_features")
    feature_stats = extract_fn()
    run_logger.info("Feature extraction finished: episodes=%s", feature_stats.get("episode_count"))
    run_logger.info("Step 3/5: train_candidate_model")
    candidate_dir = train_fn(resolved_run_id)
    run_logger.info("Training finished: candidate_dir=%s", candidate_dir)
    run_logger.info("Step 4/5: validate_candidate_model")
    validation = validate_fn(candidate_dir)
    run_logger.info("Validation finished")
    run_logger.info("Step 5/5: promote_candidate_model")
    promotion = promote_fn(candidate_dir, resolved_run_id)
    run_logger.info("Promotion finished: production_dir=%s", promotion.get("production_dir"))
    return {
        "status": "promoted",
        "run_id": resolved_run_id,
        "ingestion": ingestion_summary,
        "features": feature_stats,
        "candidate_dir": candidate_dir,
        "validation": validation,
        "promotion": promotion,
    }


def run_feature_extraction() -> dict[str, Any]:
    """Run the current offline feature extraction implementation."""
    episodes = list(discover_episodes(RAW_DATA_ROOT))
    manifest_stats = validate_manifest(episodes)
    if manifest_stats["missing"]:
        raise RuntimeError(f"Episode manifest has missing files stats={manifest_stats}")

    write_manifest(episodes, MANIFEST_PATH)
    extraction_stats = extract_all(episodes, FEATURES_DIR, progress_every=PROGRESS_EVERY)
    feature_counts = validate_feature_files(
        FEATURES_DIR,
        expected_episode_ids=[episode.episode_id for episode in episodes],
    )
    return {
        "episode_count": len(episodes),
        "manifest": manifest_stats,
        "extraction": extraction_stats,
        "feature_counts": feature_counts,
    }


def build_local_training_command(
    config: PipelineConfig,
    candidate_dir: Path,
    sentence_model: str,
) -> list[str]:
    """Build the local CPU training command."""
    return [
        sys.executable,
        "-m",
        "training.train_consequence_pattern",
        "--data-root",
        str(PROJECT_ROOT / "data" / "processed"),
        "--checkpoint-dir",
        str(candidate_dir),
        "--sentence-model",
        sentence_model,
        *config.training_extra_args,
    ]


def build_dgx_training_command(config: PipelineConfig, run_id: str, sentence_model: str) -> list[str]:
    """Build the DGX Docker training command."""
    data_dir = config.project_root / "data"
    model_dir = config.project_root / "agent_models"
    checkpoint_dir = f"/workspace/agent_models/candidates/{run_id}"
    container_sentence_model = (
        f"{checkpoint_dir}/sentence_transformer"
        if Path(sentence_model).is_dir()
        else sentence_model
    )
    command = [
        "docker",
        "run",
        "--rm",
        f"--gpus={config.dgx_docker_gpus}",
        "--ipc=host",
        "--shm-size=8g",
        "-v",
        f"{data_dir.resolve()}:/workspace/data",
        "-v",
        f"{model_dir.resolve()}:/workspace/agent_models",
    ]
    env_file = config.project_root / ".env"
    if env_file.exists():
        command.extend(["-v", f"{env_file.resolve()}:/workspace/.env:ro"])
    command.extend(
        [
            config.dgx_training_image,
            "python",
            "-m",
            "training.train_consequence_pattern",
            "--data-root",
            "/workspace/data/processed",
            "--checkpoint-dir",
            checkpoint_dir,
            "--sentence-model",
            container_sentence_model,
            *config.training_extra_args,
        ]
    )
    return command


def package_sentence_model_for_candidate(candidate_dir: Path, config: PipelineConfig) -> str:
    """Copy an existing local sentence model into the candidate if one is available."""
    source = _find_local_sentence_model(config)
    if source is None:
        return DEFAULT_REMOTE_SENTENCE_MODEL

    target = candidate_dir / "sentence_transformer"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)
    return str(target)


def validate_candidate_model(candidate_dir: Path, *, smoke_score: bool = True) -> dict[str, Any]:
    """Validate required candidate artifacts and optionally run a scoring smoke test."""
    missing = [artifact for artifact in REQUIRED_MODEL_ARTIFACTS if not (candidate_dir / artifact).exists()]
    if missing:
        raise RuntimeError(f"Candidate model is missing required artifacts: {missing}")

    if smoke_score:
        scorer = CommandRiskScorer.from_model_dir(candidate_dir)
        result = scorer.score("echo", ["hello"]).to_dict()
    else:
        result = {"skipped": True}

    return {"candidate_dir": str(candidate_dir), "smoke_score": result}


def promote_candidate_model(
    candidate_dir: Path,
    config: PipelineConfig,
    run_id: str,
) -> dict[str, str | None]:
    """Move a validated candidate into production, archiving the previous current model."""
    if not candidate_dir.is_dir():
        raise RuntimeError(f"Candidate directory does not exist: {candidate_dir}")
    if candidate_dir.resolve() == config.model_production_dir.resolve():
        raise RuntimeError("Candidate and production model directories must be different")

    production_dir = config.model_production_dir
    archive_dir: Path | None = None
    production_dir.parent.mkdir(parents=True, exist_ok=True)
    config.model_archive_root.mkdir(parents=True, exist_ok=True)

    try:
        if production_dir.exists():
            archive_dir = _unique_path(config.model_archive_root / f"{_timestamp()}_{run_id}")
            shutil.move(str(production_dir), str(archive_dir))
        shutil.move(str(candidate_dir), str(production_dir))
        _rewrite_sentence_model_path(production_dir)
    except Exception:
        if archive_dir is not None and archive_dir.exists() and not production_dir.exists():
            shutil.move(str(archive_dir), str(production_dir))
        raise

    return {
        "production_dir": str(production_dir),
        "archive_dir": str(archive_dir) if archive_dir else None,
    }


def _rewrite_sentence_model_path(model_dir: Path) -> None:
    config_path = model_dir / "consequence_pattern_config.json"
    sentence_model_dir = model_dir / "sentence_transformer"
    if not config_path.exists() or not sentence_model_dir.exists():
        return
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    payload["sentence_model"] = str(sentence_model_dir)
    config_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _find_local_sentence_model(config: PipelineConfig) -> Path | None:
    candidates = [
        config.model_production_dir / "sentence_transformer",
        config.project_root / "agent_models" / "sentence_transformer",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def _path_from_env(name: str, default: str) -> Path:
    path = Path(os.environ.get(name, default))
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def _env_bool(name: str, *, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _summary_to_dict(summary: DownloadSummary | dict[str, int]) -> dict[str, int]:
    if isinstance(summary, dict):
        return summary
    return asdict(summary)


def _make_run_id() -> str:
    return f"{_timestamp()}_{uuid.uuid4().hex[:8]}"


def _timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for idx in range(1, 1000):
        candidate = path.with_name(f"{path.name}_{idx}")
        if not candidate.exists():
            return candidate
    raise RuntimeError(f"Could not find available archive path for {path}")


def _configure_logging() -> None:
    level_name = os.environ.get("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(formatter)
        stream_handler.setLevel(level)
        root_logger.addHandler(stream_handler)

    for handler in root_logger.handlers:
        handler.setLevel(level)
        if handler.formatter is None:
            handler.setFormatter(formatter)

    log_dir = os.environ.get("PIPELINE_LOG_DIR", "").strip()
    if not log_dir:
        return

    log_path = _new_pipeline_log_path(log_dir)
    resolved_log_path = str(log_path.resolve())
    for handler in list(root_logger.handlers):
        if getattr(handler, "_scoring_agent_pipeline_log", False):
            root_logger.removeHandler(handler)
            handler.close()

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler._scoring_agent_pipeline_log = True
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level)
    root_logger.addHandler(file_handler)
    logger.info("Pipeline logs will be written to %s", resolved_log_path)


def _get_pipeline_logger():
    try:
        run_logger = get_run_logger()
    except Exception:
        return logger
    if os.environ.get("PIPELINE_LOG_DIR", "").strip():
        return _TeeLogger(run_logger, logger)
    return run_logger


class _TeeLogger:
    """Mirror Prefect run logs into the regular Python logger for file output."""

    def __init__(self, primary, secondary) -> None:
        self.primary = primary
        self.secondary = secondary

    def debug(self, message, *args, **kwargs) -> None:
        self._log("debug", message, *args, **kwargs)

    def info(self, message, *args, **kwargs) -> None:
        self._log("info", message, *args, **kwargs)

    def warning(self, message, *args, **kwargs) -> None:
        self._log("warning", message, *args, **kwargs)

    def error(self, message, *args, **kwargs) -> None:
        self._log("error", message, *args, **kwargs)

    def exception(self, message, *args, **kwargs) -> None:
        self._log("exception", message, *args, **kwargs)

    def _log(self, method_name: str, message, *args, **kwargs) -> None:
        getattr(self.primary, method_name)(message, *args, **kwargs)
        getattr(self.secondary, method_name)(message, *args, **kwargs)


def _run_logged_subprocess(command: list[str], *, cwd: Path, run_logger) -> None:
    run_logger.info("Executing training command: %s", shlex.join(command))
    process = subprocess.Popen(
        command,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    if process.stdout is not None:
        for line in process.stdout:
            message = line.rstrip()
            if message:
                run_logger.info("training | %s", message)

    return_code = process.wait()
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def _new_pipeline_log_path(log_dir: str) -> Path:
    path = Path(log_dir)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path.mkdir(parents=True, exist_ok=True)
    return path / f"{_log_timestamp()}.log"


def _log_timestamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")


def main() -> None:
    """Run the pipeline once from the command line and print a final summary."""
    load_dotenv()
    try:
        result = scoring_agent_pipeline()
    except Exception as error:
        message = str(error) or error.__class__.__name__
        print(f"Pipeline failed: {message}", file=sys.stderr)
        print("Check Prefect UI Logs for task details.", file=sys.stderr)
        raise SystemExit(1) from None

    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
