import json
from pathlib import Path


def test_training_scaffold_modules_import_without_colab_dependencies():
    import training.train_consequence_pattern as train_consequence_pattern
    from training.models.encoders import EncoderConfig
    from training.models.consequence_pattern_model import ConsequencePatternModel

    assert EncoderConfig().embedding_dim == 128
    assert hasattr(ConsequencePatternModel, "score_command")
    assert callable(train_consequence_pattern.parse_args)


def test_colab_training_notebook_is_valid_json():
    notebook_path = Path(__file__).resolve().parents[1] / "training" / "train_consequence_pattern_colab.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join(line for cell in notebook["cells"] for line in cell.get("source", []))

    assert notebook["nbformat"] == 4
    assert "training.train_consequence_pattern" in source
    assert "input_features.jsonl" in source
    assert "output_features.jsonl" in source
    assert "risk_targets.jsonl" not in source
    assert "PROJECT_DIR / 'src'" not in source


def test_training_entrypoint_is_self_contained():
    source = (Path(__file__).resolve().parents[1] / "training" / "train_consequence_pattern.py").read_text(
        encoding="utf-8"
    )

    assert "from scoring_agent" not in source
    assert "from feature_extraction" not in source
    assert "sys.path.insert" not in source


def test_training_uses_single_consequence_pattern_checkpoint_names():
    source = (Path(__file__).resolve().parents[1] / "training" / "train_consequence_pattern.py").read_text(
        encoding="utf-8"
    )

    assert "consequence_pattern_best.pt" in source
    assert "consequence_pattern_config.json" in source
    assert "risk_calibration.json" in source


def test_training_derives_command_risk_from_prediction_error():
    import training.train_consequence_pattern as train_consequence_pattern

    errors = {"low": 0.1, "mid": 0.5, "high": 0.9}
    targets = train_consequence_pattern._prediction_error_percentile_targets(
        errors,
        reference_ids=["low", "mid", "high"],
    )

    assert targets["low"] < targets["mid"] < targets["high"]
