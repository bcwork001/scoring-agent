# Agent Models

This directory contains the Consequence Pattern Model checkpoint used by the scoring API.

The model learns historical execution patterns, derives consequence surprise risk from output prediction error percentiles, and serves command-only risk inference.

Required files:

- `consequence_pattern_best.pt`
- `consequence_pattern_config.json`
- `risk_calibration.json`
- `artifact_manifest.json`
