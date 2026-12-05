from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from autopipe.contracts import TaskSpec


class SpecDraft(BaseModel):
    task_spec: TaskSpec
    questions: list[str] = Field(default_factory=list, max_length=3)  # at most 3 clarifying questions
    assumptions: list[str] = Field(default_factory=list)
    mode: str = "offline"


class SpecRevisionInput(BaseModel):
    previous: dict[str, Any]
    disagreements: list[dict[str, Any]]
