"""Candidate pipeline contract (SPEC.md section 5.2)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class CandidateFamily(StrEnum):
    baseline = "baseline"
    composition = "composition"
    finetune = "finetune"


class Level(StrEnum):
    low = "low"
    medium = "medium"
    high = "high"


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^cand_[A-Za-z0-9_]+$")
    family: CandidateFamily
    description: str
    blocks: list[str]
    expected_cost: Level = Level.medium
    expected_quality: Level = Level.medium
    requires: list[str] = Field(default_factory=list)
    rationale: str = ""
    # Concrete pipeline the experiment agent starts from (a PipelineManifest dict).
    pipeline: dict[str, Any] | None = None
    # For finetune candidates: what to train before the pipeline can run, e.g.
    # {"teacher": "registry://det-large-sim", "classes": [...], "model_name": "...", "fps": 5}.
    # The pipeline references the trained model as "registry://$FINETUNED".
    training: dict[str, Any] | None = None


class CandidateList(BaseModel):
    candidates: list[Candidate]

    @classmethod
    def from_yaml(cls, path: str | Path) -> CandidateList:
        data = yaml.safe_load(Path(path).read_text())
        if isinstance(data, list):
            data = {"candidates": data}
        return cls.model_validate(data)

    def to_yaml(self) -> str:
        return yaml.safe_dump(
            [c.model_dump(mode="json", exclude_none=True) for c in self.candidates], sort_keys=False
        )
