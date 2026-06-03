"""Manual Prefect pipeline for scoring-agent model refreshes."""

from pipeline.flow import scoring_agent_pipeline

__all__ = ["scoring_agent_pipeline"]
