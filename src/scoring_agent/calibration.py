"""Calibration helpers for command-only risk scoring."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any


DEFAULT_LOW_MAX = 33.0
DEFAULT_HIGH_MIN = 66.0


@dataclass(frozen=True)
class RiskCalibration:
    """Map model risk probability to user-facing score and level."""

    low_max: float = DEFAULT_LOW_MAX
    high_min: float = DEFAULT_HIGH_MIN
    raw: dict[str, Any] | None = None

    @classmethod
    def from_file(cls, path: Path | str) -> "RiskCalibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RiskCalibration":
        mapping = data.get("score_mapping", {})
        return cls(
            low_max=float(mapping.get("low_max", DEFAULT_LOW_MAX)),
            high_min=float(mapping.get("high_min", DEFAULT_HIGH_MIN)),
            raw=data,
        )

    def score_probability(self, probability: float) -> dict[str, float | str]:
        if not math.isfinite(probability):
            raise ValueError(f"Risk probability must be finite: {probability}")

        risk_score = max(0.0, min(100.0, probability * 100.0))
        return {
            "risk_score": risk_score,
            "risk_level": self.risk_level(risk_score),
        }

    def risk_level(self, risk_score: float) -> str:
        if risk_score >= self.high_min:
            return "high"
        if risk_score >= self.low_max:
            return "medium"
        return "low"
