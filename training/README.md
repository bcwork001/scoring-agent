# Consequence Pattern Risk Training

This directory is self-contained for Colab training. It does not require `src/`.

The model has no human ground-truth labels. It learns historical execution patterns from input, script, and output features, then derives consequence surprise risk from output prediction error percentiles.

Expected Drive layout:

```text
/content/drive/MyDrive/Colab Notebooks/procedura/
|-- training/
|   |-- train_consequence_pattern.py
|   |-- train_consequence_pattern_colab.ipynb
|   `-- models/
|-- data/processed/
|   |-- episodes.jsonl
|   `-- features/
|       |-- input_features.jsonl
|       |-- script_features.jsonl
|       |-- script_graphs.jsonl
|       `-- output_features.jsonl
`-- agent_models/
```

Run from Colab:

```bash
cd "/content/drive/MyDrive/Colab Notebooks/procedura"
python -m training.train_consequence_pattern \
  --data-root "/content/drive/MyDrive/Colab Notebooks/procedura/data/processed" \
  --checkpoint-dir "/content/drive/MyDrive/Colab Notebooks/procedura/agent_models"
```

The trained API artifacts are:

```text
agent_models/
|-- consequence_pattern_best.pt
|-- consequence_pattern_config.json
|-- risk_calibration.json
|-- artifact_manifest.json
`-- README.md
```

The deployed scoring agent only needs `src/scoring_agent/` plus `agent_models/`.
