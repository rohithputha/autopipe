"""ManagedAgentsPlatform against the real Anthropic SDK with a mocked HTTP transport.

This checks the request shapes we send (paths, bodies) and that we parse the SDK's typed events correctly.
It does not prove the live service accepts them: that needs a real key (see README, "Agentic research").
"""

from __future__ import annotations

import json
import threading
from typing import Any

import anthropic
import httpx2 as httpx

from autopipe.research.agentic import engineer_definition
from autopipe.research.platform import ManagedAgentsPlatform

TS = "2026-12-05T00:00:00Z"


def _ev(eid: str, typ: str, **kw: Any) -> dict[str, Any]:
    return {"id": eid, "type": typ, "processed_at": TS, **kw}


class FakeService:
    def __init__(self) -> None:
        self.requests: list[tuple[str, str, Any]] = []
        self.tool_result_posted = threading.Event()
        self.result_before_end: bool | None = None

    def sse(self):
        evs = [_ev("e1", "agent.message", content=[{"type": "text", "text": "Starting."}]),
               _ev("e2", "agent.custom_tool_use", name="submit_candidate",
                   input={"path": "candidate", "hypothesis": "h"}),
               _ev("e3", "session.status_idle", stop_reason={"type": "requires_action", "event_ids": ["e2"]})]
        for e in evs:
            yield f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()
        self.result_before_end = self.tool_result_posted.is_set()
        for e in [_ev("e4", "session.usage", usage={"list_cost": {"amount": "125", "currency": "USD"}}),
                  _ev("e5", "session.status_idle", stop_reason={"type": "end_turn"})]:
            yield f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()

    def __call__(self, req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content) if req.content and req.headers.get("content-type", "").startswith(
            "application/json") else None
        self.requests.append((req.method, req.url.path, body))
        p, m = req.url.path, req.method
        if p == "/v1/agents" and m == "POST":
            return httpx.Response(200, json={"id": "agent_1", "version": 1, "type": "agent", "name": body["name"]})
        if p == "/v1/environments" and m == "POST":
            return httpx.Response(200, json={"id": "env_1", "type": "environment", "name": body["name"]})
        if p == "/v1/files" and m == "POST":
            return httpx.Response(200, json={"id": "file_1", "type": "file", "filename": "a.mp4", "created_at": TS,
                                             "mime_type": "video/mp4", "size_bytes": 3})
        if p == "/v1/sessions" and m == "POST":
            return httpx.Response(200, json={"id": "sesn_1", "type": "session", "status": "running"})
        if p == "/v1/sessions/sesn_1" and m == "GET":
            return httpx.Response(200, json={"id": "sesn_1", "type": "session", "status": "running",
                                             "usage": {"list_cost": {"amount": "125", "currency": "USD"}}})
        if p == "/v1/sessions/sesn_1" and m == "POST":
            return httpx.Response(200, json={"id": "sesn_1", "type": "session", "status": "idle"})
        if p == "/v1/sessions/sesn_1/events/stream":
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=self.sse())
        if p == "/v1/sessions/sesn_1/events" and m == "GET":
            return httpx.Response(200, json={"data": [], "next_page": None})
        if p == "/v1/sessions/sesn_1/events" and m == "POST":
            if any(e["type"] == "user.custom_tool_result" for e in body["events"]):
                self.tool_result_posted.set()
            return httpx.Response(200, json={"data": []})
        return httpx.Response(404, json={"type": "error", "error": {"type": "not_found_error", "message": p}})


def test_managed_agents_platform_request_shapes(tmp_path, monkeypatch):
    monkeypatch.delenv("AUTOPIPE_MA_ENVIRONMENT_ID", raising=False)
    svc = FakeService()
    client = anthropic.Anthropic(api_key="test-key", base_url="http://fake.local", max_retries=0,
                                 http_client=httpx.Client(transport=httpx.MockTransport(svc)))
    plat = ManagedAgentsPlatform(client)
    media = tmp_path / "a.mp4"
    media.write_bytes(b"abc")
    h = plat.create_session(engineer_definition(), title="tsk_x cand_a", message=lambda h: f"data at {h.data_root}",
                            budget_usd=12.5, inputs={"dev/a.mp4": media}, metadata={"run_id": "run_1"},
                            local_workspace=tmp_path / "ws")
    assert h.id == "sesn_1" and h.submit == "archive" and h.data_root == "/mnt/session/uploads"
    assert h.trace_url == "https://platform.claude.com/workspaces/default/sessions/sesn_1"

    agent_body = next(b for m, p, b in svc.requests if p == "/v1/agents")
    assert agent_body["model"] == {"id": "claude-opus-5-5", "effort": "high"}
    tools = {t.get("name", t["type"]): t for t in agent_body["tools"]}
    assert tools["agent_toolset_20260401"]["default_config"]["permission_policy"] == {"type": "auto"}
    assert {"submit_candidate", "ask_human", "finish"} <= set(tools)
    assert tools["submit_candidate"]["type"] == "custom" and "input_schema" in tools["submit_candidate"]
    env_body = next(b for m, p, b in svc.requests if p == "/v1/environments")
    assert env_body["config"]["type"] == "cloud"
    assert env_body["config"]["networking"]["type"] == "limited"
    assert env_body["config"]["networking"]["allow_package_managers"] is True
    sess = next(b for m, p, b in svc.requests if p == "/v1/sessions")
    assert sess["agent"] == {"type": "agent", "id": "agent_1", "version": 1}
    assert sess["budget"] == {"type": "limit", "max_list_cost": {"amount": "1250", "currency": "USD"}}
    assert sess["resources"] == [{"type": "file", "file_id": "file_1", "mount_path": "/dev/a.mp4"}]
    assert sess["initial_events"][0]["content"][0]["text"] == "data at /mnt/session/uploads"

    seen = []
    for ev in plat.events("sesn_1"):
        seen.append((ev.type, ev.name, ev.stop_reason, ev.cost_usd))
        if ev.type == "custom_tool_use":
            assert ev.input == {"path": "candidate", "hypothesis": "h"}
            plat.send_tool_result("sesn_1", ev.id, "error: nope")
    assert [s[0] for s in seen] == ["message", "custom_tool_use", "idle", "usage", "idle"]
    assert seen[2][2] == "requires_action" and seen[3][3] == 1.25 and seen[4][2] == "end_turn"
    assert svc.result_before_end is True
    tr = next(b for m, p, b in svc.requests if p.endswith("/events") and m == "POST")["events"][0]
    assert tr == {"type": "user.custom_tool_result", "custom_tool_use_id": "e2",
                  "content": [{"type": "text", "text": "error: nope"}], "is_error": True}

    plat.send_message("sesn_1", "hi")
    plat.interrupt("sesn_1")
    plat.set_budget("sesn_1", 20)
    assert plat.cost_usd("sesn_1") == 1.25
    posted = [b for m, p, b in svc.requests if p.endswith("/events") and m == "POST"]
    assert posted[1]["events"][0] == {"type": "user.message", "content": [{"type": "text", "text": "hi"}]}
    assert posted[2]["events"][0] == {"type": "user.interrupt"}
    upd = [b for m, p, b in svc.requests if p == "/v1/sessions/sesn_1" and m == "POST"][-1]
    assert upd["budget"]["max_list_cost"] == {"amount": "2000", "currency": "USD"}

    # second use reuses the stored agent / environment ids instead of creating new ones
    plat2 = ManagedAgentsPlatform(client)
    plat2.create_session(engineer_definition(), title="t2", message=lambda h: "m", budget_usd=1, inputs={},
                         metadata={}, local_workspace=tmp_path / "ws2")
    assert sum(1 for m, p, _ in svc.requests if p == "/v1/agents") == 1
    assert sum(1 for m, p, _ in svc.requests if p == "/v1/environments") == 1
