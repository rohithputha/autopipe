"""Thin wrapper around the Anthropic SDK used by agents and Claude-backed blocks.

* `ask_json`  - one request, JSON answer validated against a Pydantic model.
* `run_tool_loop` - manual agentic loop over our own tools; the agent finishes by calling a
  `submit` tool whose input is validated against the agent's typed output model.

Costs are tracked from `response.usage` so budgets (api_usd) can be enforced.
"""

from __future__ import annotations

import base64
import json
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger("autopipe.llm")

DEFAULT_MODEL = os.environ.get("AUTOPIPE_CLAUDE_MODEL", "claude-opus-5-5")
# USD per million tokens (input, output). Keep in sync with published pricing.
PRICES: dict[str, tuple[float, float]] = {
    "claude-opus-5-5": (4.0, 20.0),
    "claude-sonnet-5-5": (2.0, 10.0),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-fable-5-2": (8.0, 40.0),
}
FALLBACK_BETA = "server-side-fallback-2026-07-01"

M = TypeVar("M", bound=BaseModel)


class LLMUnavailable(RuntimeError):
    pass


class LLMRefusal(RuntimeError):
    pass


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    usd: float = 0.0
    calls: int = 0

    def add(self, model: str, usage: Any) -> None:
        pin, pout = PRICES.get(model, PRICES["claude-opus-5-5"])
        it = int(getattr(usage, "input_tokens", 0) or 0) + int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        ot = int(getattr(usage, "output_tokens", 0) or 0)
        cr = int(getattr(usage, "cache_read_input_tokens", 0) or 0)
        self.input_tokens += it + cr
        self.output_tokens += ot
        self.usd += (it * pin + cr * pin * 0.05 + ot * pout) / 1e6
        self.calls += 1


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]
    fn: Callable[[dict[str, Any]], Any]


@dataclass
class ClaudeClient:
    model: str = DEFAULT_MODEL
    effort: str = "medium"
    usage: Usage = field(default_factory=Usage)
    _client: Any = None

    @staticmethod
    def available() -> bool:
        from autopipe.registry import _anthropic_credentials

        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False
        return _anthropic_credentials() and os.environ.get("AUTOPIPE_OFFLINE") != "1"

    def _c(self) -> Any:
        if self._client is None:
            if not self.available():
                raise LLMUnavailable("Anthropic SDK or credentials not available (or AUTOPIPE_OFFLINE=1)")
            import anthropic

            self._client = anthropic.Anthropic()
        return self._client

    def _create(self, **kw: Any) -> Any:
        resp = self._c().beta.messages.create(
            model=self.model,
            betas=[FALLBACK_BETA],
            fallbacks="default",
            output_config={**kw.pop("output_config", {}), "effort": self.effort},
            **kw,
        )
        self.usage.add(self.model, resp.usage)
        if resp.stop_reason == "refusal":
            raise LLMRefusal(f"model declined: {getattr(resp, 'stop_details', None)}")
        return resp

    # ------------------------------------------------------------------ one-shot JSON
    def ask_json(self, system: str, content: list[dict[str, Any]], out_model: type[M], max_tokens: int = 4096) -> M:
        schema = strict_schema(out_model)
        resp = self._create(
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        text = next(b.text for b in resp.content if b.type == "text")
        return out_model.model_validate(json.loads(text))

    # ------------------------------------------------------------------ agent loop
    def run_tool_loop(self, system: str, user: str, tools: list[Tool], out_model: type[M],
                      max_turns: int = 12, max_tokens: int = 16000) -> M:
        submit = {
            "name": "submit",
            "description": "Submit your final answer. Call exactly once when done; input must match the schema.",
            "input_schema": out_model.model_json_schema(),
        }
        tool_defs = [{"name": t.name, "description": t.description, "input_schema": t.input_schema} for t in tools]
        by_name = {t.name: t for t in tools}
        messages: list[dict[str, Any]] = [{"role": "user", "content": user}]
        for _ in range(max_turns):
            resp = self._create(max_tokens=max_tokens, system=system, tools=[*tool_defs, submit], messages=messages)
            messages.append({"role": "assistant", "content": resp.content})
            if resp.stop_reason == "pause_turn":
                continue
            uses = [b for b in resp.content if b.type == "tool_use"]
            if not uses:
                messages.append({"role": "user", "content": "Call the `submit` tool with your final answer."})
                continue
            results = []
            final: M | None = None
            for b in uses:
                try:
                    if b.name == "submit":
                        final = out_model.model_validate(b.input)
                        results.append({"type": "tool_result", "tool_use_id": b.id, "content": "accepted"})
                    elif b.name in by_name:
                        out = by_name[b.name].fn(dict(b.input))
                        results.append({"type": "tool_result", "tool_use_id": b.id,
                                        "content": out if isinstance(out, str) else json.dumps(out, default=str)[:20000]})
                    else:
                        raise KeyError(f"unknown tool {b.name}")
                except (ValidationError, Exception) as e:  # tool errors go back to the model
                    final = None if b.name == "submit" else final
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Error: {e}"[:4000],
                                    "is_error": True})
            messages.append({"role": "user", "content": results})
            if final is not None:
                return final
        raise RuntimeError(f"agent did not submit a valid answer within {max_turns} turns")


def image_block(jpeg: bytes) -> dict[str, Any]:
    return {"type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": base64.standard_b64encode(jpeg).decode()}}


def strict_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON schema with additionalProperties:false and all properties required (structured outputs)."""
    schema = model.model_json_schema()

    def fix(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"])
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)

    fix(schema)
    return schema
