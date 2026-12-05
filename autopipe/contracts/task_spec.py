"""Task Spec contract (SPEC.md section 5.1)."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Modality(StrEnum):
    video = "video"
    audio = "audio"
    image = "image"
    multimodal = "multimodal"


class OutputType(StrEnum):
    classification = "classification"
    detection = "detection"
    temporal_events = "temporal_events"
    retrieval = "retrieval"
    caption = "caption"
    segmentation = "segmentation"
    extraction = "extraction"  # structured items with timestamps (e.g. meeting action items)


class DeployTarget(StrEnum):
    cpu = "cpu"
    gpu_t4 = "gpu_t4"
    gpu_a10 = "gpu_a10"
    edge_jetson = "edge_jetson"


SCHEMA_TYPES = {"float", "int", "str", "bool", "list", "dict", "list[float]", "list[str]"}


class InputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    format: str
    typical_duration_s: float | None = None
    fps: float | None = None
    resolution: str | None = None


class OutputSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: OutputType
    schema_: dict[str, str] = Field(alias="schema", default_factory=dict)
    labels: list[str] = Field(default_factory=list)

    @field_validator("schema_")
    @classmethod
    def _known_types(cls, v: dict[str, str]) -> dict[str, str]:
        bad = {k: t for k, t in v.items() if t not in SCHEMA_TYPES}
        if bad:
            raise ValueError(f"unknown field types in output schema: {bad}; allowed: {sorted(SCHEMA_TYPES)}")
        return v


KNOWN_PRIMARY_METRICS = (
    "event_f1@iou",
    "map@",
    "accuracy",
    "macro_f1",
    "f1",
    "recall@",
    "judge_f1",
    "mean_time_error",
)


class MetricSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    primary: str
    secondary: list[str] = Field(default_factory=list)
    min_acceptable: float = Field(ge=0.0)
    higher_is_better: bool = True

    @field_validator("primary")
    @classmethod
    def _known_metric(cls, v: str) -> str:
        if not v.lower().startswith(KNOWN_PRIMARY_METRICS):
            raise ValueError(f"unknown primary metric {v!r}; must start with one of {KNOWN_PRIMARY_METRICS}")
        return v


class Constraints(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_latency_per_minute_video_s: float | None = None
    max_latency_per_item_s: float | None = None
    deploy_target: DeployTarget = DeployTarget.cpu
    max_cost_per_hour_video_usd: float | None = None


class Budget(BaseModel):
    model_config = ConfigDict(extra="forbid")
    gpu_hours: float = Field(gt=0)
    api_usd: float = Field(ge=0)
    wall_clock_hours: float = Field(gt=0)


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    task_id: str = Field(pattern=r"^tsk_[A-Za-z0-9_]+$")
    title: str = Field(min_length=3)
    description: str
    modality: Modality
    input: InputSpec
    output: OutputSpec
    metric: MetricSpec
    constraints: Constraints = Field(default_factory=Constraints)
    budget: Budget
    # Free-form hints that blocks can use (e.g. object classes, distance threshold).
    hints: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _metric_matches_output(self) -> TaskSpec:
        p = self.metric.primary.lower()
        expected = {
            OutputType.temporal_events: ("event_f1",),
            OutputType.detection: ("map@",),
            OutputType.classification: ("accuracy", "macro_f1", "f1"),
            OutputType.retrieval: ("recall@",),
            OutputType.extraction: ("judge_f1",),
        }.get(self.output.type)
        if expected and not p.startswith(expected):
            raise ValueError(
                f"metric {self.metric.primary!r} does not fit output type {self.output.type.value}; "
                f"expected one of {expected}"
            )
        return self

    # ---- io helpers -------------------------------------------------------
    @classmethod
    def from_yaml(cls, path: str | Path) -> TaskSpec:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json", by_alias=True), sort_keys=False)
