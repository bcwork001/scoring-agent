import json
import logging
import re
import sys
from pathlib import Path

import pytest

from data_ingestion.sftp_downloader import DownloadSummary
from pipeline.flow import (
    PipelineConfig,
    _configure_logging,
    _run_logged_subprocess,
    build_dgx_training_command,
    build_local_training_command,
    main,
    promote_candidate_model,
    run_pipeline,
    validate_candidate_model,
)


def _summary(downloaded_count):
    return DownloadSummary(
        scanned_directory_count=1,
        skipped_directory_count=0,
        discovered_count=downloaded_count,
        skipped_count=0,
        downloaded_count=downloaded_count,
        failed_count=0,
    )


def _config(tmp_path, backend="local_cpu"):
    return PipelineConfig(
        project_root=tmp_path,
        training_backend=backend,
        model_production_dir=tmp_path / "agent_models" / "current",
        model_candidate_root=tmp_path / "agent_models" / "candidates",
        model_archive_root=tmp_path / "agent_models" / "archive",
        dgx_training_image="scoring-agent-training:dgx",
        dgx_docker_gpus="all",
        train_on_no_new_data=False,
        training_extra_args=("--consequence-epochs", "1", "--risk-epochs", "1"),
    )


def test_pipeline_skips_after_ingestion_when_no_new_files(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CANDIDATE_ROOT", str(tmp_path / "candidates"))
    monkeypatch.setenv("SCORING_AGENT_MODEL_DIR", str(tmp_path / "current"))
    monkeypatch.setenv("MODEL_ARCHIVE_ROOT", str(tmp_path / "archive"))

    def should_not_run(*_args, **_kwargs):
        raise AssertionError("downstream steps should be skipped")

    result = run_pipeline(
        run_id="run-1",
        ingest_fn=lambda: _summary(0),
        extract_fn=should_not_run,
        train_fn=should_not_run,
        validate_fn=should_not_run,
        promote_fn=should_not_run,
    )

    assert result["status"] == "skipped"
    assert result["reason"] == "no_new_files"


def test_pipeline_continues_when_ingestion_downloads_files(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CANDIDATE_ROOT", str(tmp_path / "candidates"))
    monkeypatch.setenv("SCORING_AGENT_MODEL_DIR", str(tmp_path / "current"))
    monkeypatch.setenv("MODEL_ARCHIVE_ROOT", str(tmp_path / "archive"))
    calls = []

    result = run_pipeline(
        run_id="run-2",
        ingest_fn=lambda: _summary(2),
        extract_fn=lambda: calls.append("extract") or {"episode_count": 2},
        train_fn=lambda run_id: calls.append(("train", run_id)) or str(tmp_path / "candidate"),
        validate_fn=lambda candidate_dir: calls.append(("validate", candidate_dir)) or {"ok": True},
        promote_fn=lambda candidate_dir, run_id: calls.append(("promote", candidate_dir, run_id))
        or {"production_dir": str(tmp_path / "current"), "archive_dir": None},
    )

    assert result["status"] == "promoted"
    assert calls[0] == "extract"
    assert calls[1] == ("train", "run-2")
    assert calls[-1][0] == "promote"


def test_training_backend_commands_are_built_from_env_config(tmp_path):
    config = _config(tmp_path)
    candidate_dir = tmp_path / "agent_models" / "candidates" / "run-3"

    local_command = build_local_training_command(config, candidate_dir, "agent_models/current/sentence_transformer")
    assert local_command[:3] == [sys.executable, "-m", "training.train_consequence_pattern"]
    assert "--checkpoint-dir" in local_command
    assert str(candidate_dir) in local_command
    assert "--consequence-epochs" in local_command

    (candidate_dir / "sentence_transformer").mkdir(parents=True)
    dgx_command = build_dgx_training_command(config, "run-3", str(candidate_dir / "sentence_transformer"))
    assert dgx_command[:4] == ["docker", "run", "--rm", "--gpus=all"]
    assert "scoring-agent-training:dgx" in dgx_command
    assert "/workspace/agent_models/candidates/run-3" in dgx_command


def test_validate_candidate_requires_all_artifacts(tmp_path):
    candidate_dir = tmp_path / "candidate"
    candidate_dir.mkdir()
    (candidate_dir / "consequence_pattern_best.pt").write_text("checkpoint", encoding="utf-8")

    with pytest.raises(RuntimeError, match="missing required artifacts"):
        validate_candidate_model(candidate_dir, smoke_score=False)


def test_promote_candidate_archives_existing_current(tmp_path):
    config = _config(tmp_path)
    candidate_dir = config.model_candidate_root / "run-4"
    current_dir = config.model_production_dir
    candidate_dir.mkdir(parents=True)
    current_dir.mkdir(parents=True)
    (candidate_dir / "marker.txt").write_text("new", encoding="utf-8")
    (current_dir / "marker.txt").write_text("old", encoding="utf-8")
    (candidate_dir / "sentence_transformer").mkdir()
    (candidate_dir / "consequence_pattern_config.json").write_text(
        json.dumps({"sentence_model": "old/path"}),
        encoding="utf-8",
    )

    result = promote_candidate_model(candidate_dir, config, "run-4")

    assert Path(result["production_dir"], "marker.txt").read_text(encoding="utf-8") == "new"
    assert result["archive_dir"] is not None
    assert Path(result["archive_dir"], "marker.txt").read_text(encoding="utf-8") == "old"
    payload = json.loads((config.model_production_dir / "consequence_pattern_config.json").read_text(encoding="utf-8"))
    assert Path(payload["sentence_model"]).parts[-3:] == ("agent_models", "current", "sentence_transformer")


def test_failed_validation_does_not_promote_candidate(monkeypatch, tmp_path):
    monkeypatch.setenv("MODEL_CANDIDATE_ROOT", str(tmp_path / "candidates"))
    monkeypatch.setenv("SCORING_AGENT_MODEL_DIR", str(tmp_path / "current"))
    monkeypatch.setenv("MODEL_ARCHIVE_ROOT", str(tmp_path / "archive"))
    current_dir = tmp_path / "current"
    current_dir.mkdir()
    (current_dir / "marker.txt").write_text("old", encoding="utf-8")

    with pytest.raises(RuntimeError, match="bad candidate"):
        run_pipeline(
            run_id="run-5",
            ingest_fn=lambda: _summary(1),
            extract_fn=lambda: {"episode_count": 1},
            train_fn=lambda run_id: str(tmp_path / "candidate"),
            validate_fn=lambda candidate_dir: (_ for _ in ()).throw(RuntimeError("bad candidate")),
            promote_fn=lambda candidate_dir, run_id: (_ for _ in ()).throw(AssertionError("should not promote")),
        )

    assert (current_dir / "marker.txt").read_text(encoding="utf-8") == "old"


def test_pipeline_cli_prints_short_error_without_traceback(monkeypatch, capsys):
    def fail_pipeline():
        raise RuntimeError("SFTP ingestion failed for 3 files")

    monkeypatch.setattr("pipeline.flow.scoring_agent_pipeline", fail_pipeline)

    with pytest.raises(SystemExit) as error:
        main()

    captured = capsys.readouterr()
    assert error.value.code == 1
    assert "Pipeline failed: SFTP ingestion failed for 3 files" in captured.err
    assert "Check Prefect UI Logs for task details." in captured.err
    assert "Traceback" not in captured.err
    assert captured.out == ""


def test_pipeline_logging_writes_to_configured_file(monkeypatch, tmp_path):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("PIPELINE_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    try:
        _configure_logging()
        logging.getLogger("pipeline.flow").info("file-log-smoke")
        _flush_logging_handlers()

        log_file = _single_timestamp_log_file(log_dir)
        assert "file-log-smoke" in log_file.read_text(encoding="utf-8")
    finally:
        _remove_pipeline_file_handlers()


def test_logged_subprocess_output_is_written_to_log_file(monkeypatch, tmp_path):
    log_dir = tmp_path / "logs"
    monkeypatch.setenv("PIPELINE_LOG_DIR", str(log_dir))
    monkeypatch.setenv("LOG_LEVEL", "INFO")

    try:
        _configure_logging()
        _run_logged_subprocess(
            [
                sys.executable,
                "-c",
                "import sys; print('subprocess stdout'); print('subprocess stderr', file=sys.stderr)",
            ],
            cwd=tmp_path,
            run_logger=logging.getLogger("pipeline.flow"),
        )
        _flush_logging_handlers()

        log_file = _single_timestamp_log_file(log_dir)
        log_text = log_file.read_text(encoding="utf-8")
        assert "subprocess stdout" in log_text
        assert "subprocess stderr" in log_text
    finally:
        _remove_pipeline_file_handlers()


def _flush_logging_handlers() -> None:
    for handler in logging.getLogger().handlers:
        handler.flush()


def _single_timestamp_log_file(log_dir: Path) -> Path:
    log_files = list(log_dir.glob("*.log"))
    assert len(log_files) == 1
    assert re.fullmatch(r"\d{8}T\d{12}Z", log_files[0].stem)
    return log_files[0]


def _remove_pipeline_file_handlers() -> None:
    root_logger = logging.getLogger()
    for handler in list(root_logger.handlers):
        if isinstance(handler, logging.FileHandler) and getattr(handler, "_scoring_agent_pipeline_log", False):
            root_logger.removeHandler(handler)
            handler.close()
