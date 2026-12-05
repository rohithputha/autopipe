"""Pydantic contracts. Every cross-module data structure lives here."""

from autopipe.contracts.candidate import Candidate, CandidateFamily, CandidateList
from autopipe.contracts.experiment import (
    BudgetUsage,
    ExperimentRecord,
    ExperimentStatus,
    GateMode,
    RunCreate,
    RunState,
)
from autopipe.contracts.manifest import BlockSpec, PipelineManifest
from autopipe.contracts.outputs import (
    BoxLabel,
    ClassificationLabel,
    DataProfile,
    ExtractedItem,
    RetrievalResult,
    TemporalEvent,
)
from autopipe.contracts.task_spec import Budget, MetricSpec, OutputType, TaskSpec

__all__ = [
    "BlockSpec",
    "BoxLabel",
    "Budget",
    "BudgetUsage",
    "Candidate",
    "CandidateFamily",
    "CandidateList",
    "ClassificationLabel",
    "DataProfile",
    "ExperimentRecord",
    "ExperimentStatus",
    "ExtractedItem",
    "GateMode",
    "MetricSpec",
    "OutputType",
    "PipelineManifest",
    "RetrievalResult",
    "RunCreate",
    "RunState",
    "TaskSpec",
    "TemporalEvent",
]
