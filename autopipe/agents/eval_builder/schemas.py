from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ReviewDecision(BaseModel):
    item_id: str
    action: Literal["accept", "fix", "reject"]
    labels: dict[str, Any] | None = None  # required for "fix"


class Gate1Submission(BaseModel):
    decisions: list[ReviewDecision]
    spec_overrides: dict[str, Any] | None = None
    force: bool = False  # freeze even if agreement < 80 % (human override)


class LabelingTask(BaseModel):
    item_id: str
    media_url: str
    media_kind: str
    output_type: str
    auto_labels: dict[str, Any]
    stratum: str
    status: str


class ReviewSummary(BaseModel):
    reviewed: int
    accepted: int
    fixed: int
    rejected: int
    agreement: float
    disagreements: list[dict[str, Any]] = Field(default_factory=list)
