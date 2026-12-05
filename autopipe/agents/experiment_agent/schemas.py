from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Proposal(BaseModel):
    candidate_id: str
    parent_experiment_id: str | None = None
    hypothesis: str = Field(min_length=5, description="one line: what we expect and why")
    change: str = Field(description="the one major thing changed vs the parent")
    manifest: dict[str, Any]
    kind: Literal["experiment", "finetune"] = "experiment"
    training: dict[str, Any] | None = None


class FailureAnalysis(BaseModel):
    experiment_id: str
    n_cases_reviewed: int
    categories: dict[str, int]  # perception | temporal | semantic | cost -> count
    dominant: str
    summary: str
    examples: list[dict[str, Any]] = Field(default_factory=list)


class ExperimentPlan(BaseModel):
    analysis: FailureAnalysis | None = None
    proposals: list[Proposal] = Field(default_factory=list)
    stop: bool = False
    stop_reason: str = ""
    mode: str = "offline"
