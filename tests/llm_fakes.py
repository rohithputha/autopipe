"""Fake model endpoints for tests: Anthropic Messages (for the SDK through httpx2) and helpers. Never real models."""

from __future__ import annotations

import json
import threading
from typing import Any

import httpx2


def tool_use(name: str, args: dict[str, Any], tid: str) -> dict[str, Any]:
    return {"type": "tool_use", "id": tid, "name": name, "input": args}


def text(t: str) -> dict[str, Any]:
    return {"type": "text", "text": t}


def anthropic_sse(blocks: list[dict[str, Any]], usage: dict[str, Any], model: str) -> bytes:
    stop = "tool_use" if any(b["type"] == "tool_use" for b in blocks) else "end_turn"
    ev: list[dict[str, Any]] = [{"type": "message_start", "message": {
        "id": "msg_fake", "type": "message", "role": "assistant", "model": model, "content": [],
        "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": 1,
                  "cache_read_input_tokens": usage.get("cache_read_input_tokens", 0),
                  "cache_creation_input_tokens": usage.get("cache_creation_input_tokens", 0)}}}]
    for i, b in enumerate(blocks):
        if b["type"] == "text":
            ev.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            ev.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}})
        else:
            ev.append({"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}})
            ev.append({"type": "content_block_delta", "index": i, "delta": {
                "type": "input_json_delta", "partial_json": json.dumps(b["input"])}})
        ev.append({"type": "content_block_stop", "index": i})
    ev.append({"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
               "usage": {"output_tokens": usage.get("output_tokens", 0)}})
    ev.append({"type": "message_stop"})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ev).encode()


class FakeAnthropic:
    """api.anthropic.com stand-in. `brain(body)` returns content blocks, or an httpx2.Response (an error)."""

    def __init__(self, brain: Any, usage: dict[str, Any] | None = None):
        self.brain = brain
        self.usage = usage or {"input_tokens": 1000, "output_tokens": 500}
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.lock = threading.Lock()

    def __call__(self, req: httpx2.Request) -> httpx2.Response:
        path = req.url.path
        if path.endswith("/v1/models"):
            return httpx2.Response(200, json={"data": [{"id": "claude-opus-5-5", "type": "model",
                                                        "display_name": "Claude Opus 5.5",
                                                        "created_at": "2026-01-01T00:00:00Z"}],
                                              "has_more": False, "first_id": None, "last_id": None})
        body = json.loads(req.content)
        if path.endswith("/count_tokens"):
            return httpx2.Response(200, json={"input_tokens": 42})
        with self.lock:
            self.bodies.append(body)
            self.headers.append(dict(req.headers))
            out = self.brain(body)
        if isinstance(out, httpx2.Response):
            return out
        model = body.get("model", "claude-opus-5-5")
        if body.get("stream"):
            return httpx2.Response(200, content=anthropic_sse(out, self.usage, model),
                                   headers={"content-type": "text/event-stream"})
        return httpx2.Response(200, json={
            "id": "msg_fake", "type": "message", "role": "assistant", "model": model, "content": out,
            "stop_reason": "tool_use" if any(b["type"] == "tool_use" for b in out) else "end_turn",
            "stop_sequence": None, "usage": self.usage})


def anthropic_client(fake: FakeAnthropic) -> Any:
    import anthropic

    return anthropic.Anthropic(api_key="sk-ant-test-not-real", base_url="http://fake-anthropic.local",
                               max_retries=0, http_client=httpx2.Client(transport=httpx2.MockTransport(fake)))
