from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autopipe.agents.catalog import block_catalog, latency_per_minute, model_catalog, validate_manifest
from autopipe.contracts import ExperimentRecord, TaskSpec
from autopipe.llm import Tool
from autopipe.registry import ModelRegistry


def leaderboard(exps: list[ExperimentRecord]) -> list[dict[str, Any]]:
    rows = []
    for e in exps:
        m = e.metrics_json or {}
        rows.append({"experiment_id": e.id, "candidate_id": e.candidate_id, "status": e.status.value,
                     "primary": m.get("primary"), "precision": m.get("precision"), "recall": m.get("recall"),
                     "constraint_violations": m.get("constraint_violations", []),
                     "latency_per_minute_s": m.get("latency_per_minute_s"), "api_usd": e.api_usd,
                     "gpu_seconds": e.gpu_seconds, "notes": e.notes[:300], "parent_id": e.parent_id})
    rows.sort(key=lambda r: -(r["primary"] if isinstance(r["primary"], (int, float)) else -1))
    return rows


def failure_cases(exp: ExperimentRecord, n: int = 10) -> list[dict[str, Any]]:
    if not exp.artifact_uri or not Path(exp.artifact_uri).exists():
        return []
    res = json.loads(Path(exp.artifact_uri).read_text())
    items = sorted(res.get("per_item", []), key=lambda r: r.get("score", 0))
    return items[:n]


def make_tools(spec: TaskSpec, exps: list[ExperimentRecord], reg: ModelRegistry) -> list[Tool]:
    by_id = {e.id: e for e in exps}
    obj: dict[str, Any] = {"type": "object", "properties": {}}
    return [
        Tool("get_task_spec", "The frozen task spec.", obj, lambda _: spec.model_dump(mode="json", by_alias=True)),
        Tool("get_leaderboard", "All experiments so far, best first.", obj, lambda _: leaderboard(exps)),
        Tool("get_experiment", "Full config of one experiment.", {"type": "object", "properties": {
            "experiment_id": {"type": "string"}}, "required": ["experiment_id"]},
             lambda i: by_id[i["experiment_id"]].model_dump(mode="json")),
        Tool("get_failure_cases", "Lowest-scoring eval items (prediction vs reference) for an experiment.",
             {"type": "object", "properties": {"experiment_id": {"type": "string"}, "n": {"type": "integer"}},
              "required": ["experiment_id"]},
             lambda i: failure_cases(by_id[i["experiment_id"]], int(i.get("n", 10)))),
        Tool("list_models", "Registry models with availability.", {"type": "object", "properties": {
            "task": {"type": "string"}}}, lambda i: model_catalog(reg, i.get("task"))),
        Tool("list_blocks", "Registered block types.", obj, lambda _: block_catalog()),
        Tool("validate_pipeline", "Validate a manifest; returns problems and the latency estimate.",
             {"type": "object", "properties": {"manifest": {"type": "object"}}, "required": ["manifest"]},
             lambda i: {"problems": validate_manifest(i["manifest"], reg),
                        "latency_s_per_video_minute": latency_per_minute(i["manifest"], reg,
                                                                         spec.constraints.deploy_target.value)}),
    ]
