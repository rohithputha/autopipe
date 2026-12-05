from __future__ import annotations

from typing import Any

from autopipe.agents.catalog import block_catalog, latency_per_minute, model_catalog, validate_manifest
from autopipe.contracts import TaskSpec
from autopipe.contracts.outputs import DataProfile
from autopipe.llm import Tool
from autopipe.registry import ModelRegistry


def make_tools(spec: TaskSpec, profile: DataProfile, reg: ModelRegistry) -> list[Tool]:
    obj: dict[str, Any] = {"type": "object", "properties": {}}
    return [
        Tool("get_task_spec", "The frozen task spec.", obj, lambda _: spec.model_dump(mode="json", by_alias=True)),
        Tool("get_data_profile", "Data profile (summary).", obj,
             lambda _: {**profile.model_dump(exclude={"files"}), "files_sample": profile.files[:5]}),
        Tool("list_blocks", "All registered block types with typed ports and param schemas.", obj,
             lambda _: block_catalog()),
        Tool("list_models", "Registry models (optionally filtered by task) with tier, latency, price, availability.",
             {"type": "object", "properties": {"task": {"type": "string"}}},
             lambda i: model_catalog(reg, i.get("task"))),
        Tool("validate_pipeline", "Validate a pipeline manifest dict. Returns problems and the latency estimate.",
             {"type": "object", "properties": {"manifest": {"type": "object"}}, "required": ["manifest"]},
             lambda i: {"problems": validate_manifest(i["manifest"], reg),
                        "latency_s_per_video_minute": latency_per_minute(i["manifest"], reg,
                                                                         spec.constraints.deploy_target.value)}),
    ]
