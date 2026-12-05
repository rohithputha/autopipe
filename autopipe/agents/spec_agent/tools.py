from __future__ import annotations

from typing import Any

from autopipe.contracts import TaskSpec
from autopipe.contracts.outputs import DataProfile
from autopipe.llm import Tool


def make_tools(profile: DataProfile, label_examples: dict[str, Any] | None) -> list[Tool]:
    def get_profile(_: dict[str, Any]) -> Any:
        return profile.model_dump()

    def get_label_examples(_: dict[str, Any]) -> Any:
        if not label_examples:
            return "no labels were provided"
        return dict(list(label_examples.items())[:3])

    def validate_spec(inp: dict[str, Any]) -> Any:
        TaskSpec.model_validate(inp["task_spec"])
        return "valid"

    return [
        Tool("get_data_profile", "Return the data profile of the upload.", {"type": "object", "properties": {}},
             get_profile),
        Tool("get_label_examples", "Return up to 3 user-provided labelled examples (if any).",
             {"type": "object", "properties": {}}, get_label_examples),
        Tool("validate_spec", "Validate a candidate task spec; returns 'valid' or an error.",
             {"type": "object", "properties": {"task_spec": {"type": "object"}}, "required": ["task_spec"]},
             validate_spec),
    ]
