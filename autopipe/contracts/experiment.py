"""Experiment record (SPEC.md section 5.3) and run-level contracts."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ExperimentStatus(StrEnum):
    pending = "pending"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    killed_budget = "killed_budget"
    cancelled = "cancelled"


class ExperimentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    run_id: str
    candidate_id: str
    parent_id: str | None = None
    config_json: dict[str, Any]
    code_hash: str
    data_version: str
    eval_version: str
    seed: int = 0
    status: ExperimentStatus = ExperimentStatus.pending
    metrics_json: dict[str, Any] = Field(default_factory=dict)
    gpu_seconds: float = 0.0
    api_usd: float = 0.0
    started_at: datetime | None = None
    finished_at: datetime | None = None
    artifact_uri: str | None = None
    notes: str = ""  # hypothesis first; failure reason appended on failure


class RunState(StrEnum):
    created = "created"
    profiling = "profiling"
    spec_drafted = "spec_drafted"
    eval_drafted = "eval_drafted"
    awaiting_gate1 = "awaiting_gate1"
    eval_frozen = "eval_frozen"
    researching = "researching"
    experimenting = "experimenting"
    awaiting_gate2 = "awaiting_gate2"
    packaging = "packaging"
    completed = "completed"
    failed = "failed"
    budget_exceeded = "budget_exceeded"
    stopped = "stopped"

    @property
    def terminal(self) -> bool:
        return self in {RunState.completed, RunState.failed, RunState.budget_exceeded, RunState.stopped}


class GateMode(StrEnum):
    human = "human"
    auto = "auto"  # tests / unattended examples only; recorded in the Run Report


class RunCreate(BaseModel):
    description: str
    data_dir: str
    task_spec: dict[str, Any] | None = None  # optional pre-written spec
    gate_mode: GateMode = GateMode.human
    labels_dir: str | None = None  # optional user-provided labels
    max_rounds: int = 2
    parallelism: int = 2
    backend: str = "local"  # local | docker
    # catalog: offline research + block pipelines. agentic: a Researcher agent proposes approaches and one Engineer
    # agent per approach writes and iterates real code (needs Claude credentials; see autopipe/research/).
    research_mode: str = Field("catalog", pattern="^(catalog|agentic)$")
    agent_budget_usd: float | None = None  # per Engineer session; default: 90% of the API budget split evenly
    researcher_budget_usd: float | None = None
    agent_provider: str = Field("claude", pattern="^(claude|chatgpt)$")  # whose models/subscription the agents use
    # the agent loop: managed (Claude Managed Agents), hermes (Hermes Agent, local), loop (built-in, ChatGPT only);
    # default: managed for Claude, hermes for ChatGPT when it is set up, else loop
    agent_harness: str = Field("default", pattern="^(default|managed|hermes|loop)$")
    max_submissions: int = 8  # per Engineer
    agent_wall_hours: float | None = None  # default: 90% of the remaining wall-clock budget


class BudgetUsage(BaseModel):
    gpu_seconds: float = 0.0
    api_usd: float = 0.0
    wall_clock_s: float = 0.0
