"""Hermes harness, end to end against a real Hermes Agent install and scripted fake models (never real models).

Needs a prepared Hermes: set AUTOPIPE_TEST_HERMES_BIN (the `hermes` executable) and AUTOPIPE_TEST_HERMES_HOME (a
root prepared by `autopipe hermes-setup`). Skipped otherwise. Agents' commands run on this machine (sandbox=local).
"""

from __future__ import annotations

import base64
import json
import os
import threading
from typing import Any

import httpx
import pytest
import yaml

from autopipe.contracts import RunCreate, RunState
from autopipe.orchestrator.engine import Orchestrator
from autopipe.research.hermes_platform import HermesPlatform
from autopipe.research.model_proxy import ModelProxy
from autopipe.research.platform import AgentDefinition
from tests.conftest import EXAMPLES
from tests.llm_fakes import FakeAnthropic, anthropic_client, text, tool_use

BIN, HOME = os.environ.get("AUTOPIPE_TEST_HERMES_BIN"), os.environ.get("AUTOPIPE_TEST_HERMES_HOME")
pytestmark = [pytest.mark.hermes, pytest.mark.skipif(
    not (BIN and HOME), reason="set AUTOPIPE_TEST_HERMES_BIN and AUTOPIPE_TEST_HERMES_HOME to a prepared Hermes")]

MODEL = "gpt-fake-for-tests"


# ------------------------------------------------------------------------------------ a fake Responses endpoint
def _sse(items: list[dict[str, Any]]) -> bytes:
    ev: list[dict[str, Any]] = [{"type": "response.created", "response": {"id": "resp_1", "status": "in_progress",
                                                                           "output": []}}]
    for i, it in enumerate(items):
        ev.append({"type": "response.output_item.added", "output_index": i, "item": it})
        ev.append({"type": "response.output_item.done", "output_index": i, "item": it})
    ev.append({"type": "response.completed", "response": {
        "id": "resp_1", "object": "response", "status": "completed", "model": MODEL, "output": items,
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120}}})
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in ev).encode()


def fc(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return {"type": "function_call", "id": f"fc_{cid}", "call_id": cid, "name": name, "arguments": json.dumps(args),
            "status": "completed"}


def msg(t: str) -> dict[str, Any]:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": t, "annotations": []}]}


class FakeResponses:
    def __init__(self, brain: Any):
        self.brain = brain
        self.bodies: list[dict[str, Any]] = []
        self.lock = threading.Lock()

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"slug": MODEL, "visibility": "list"}]})
        body = json.loads(req.content)
        with self.lock:
            self.bodies.append(body)
        tools = [t.get("name", "") for t in body.get("tools") or []]
        if not any(n.startswith("mcp__autopipe__") for n in tools):  # Hermes's own side calls (titles, ...)
            return httpx.Response(200, content=_sse([msg("Fake title")]), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, content=_sse(self.brain(body, tools)), headers={"content-type": "text/event-stream"})


class PlanAuth:
    def access_token(self) -> str:
        return "plan-token"

    def signed_in(self) -> bool:
        return True


def _outs(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [i for i in body.get("input") or [] if isinstance(i, dict) and i.get("type") == "function_call_output"]


def _tool(tools: list[str], suffix: str) -> str:
    return next(n for n in tools if n.endswith(suffix))


@pytest.fixture
def hermes_env(monkeypatch):
    monkeypatch.setenv("AUTOPIPE_HERMES_BIN", BIN or "")
    monkeypatch.setenv("AUTOPIPE_HERMES_HOME", HOME or "")
    monkeypatch.setenv("AUTOPIPE_HERMES_SANDBOX", "local")
    monkeypatch.setenv("AUTOPIPE_CHATGPT_MODEL", MODEL)


def _chatgpt(brain: Any) -> tuple[HermesPlatform, FakeResponses, ModelProxy]:
    fake = FakeResponses(brain)
    proxy = ModelProxy(chatgpt_auth=PlanAuth(), openai_transport=httpx.MockTransport(fake.handler))
    return HermesPlatform("chatgpt", proxy=proxy), fake, proxy


def _collect(p: HermesPlatform, sid: str, answers: dict[str, str] | None = None) -> list[Any]:
    evs = []
    for ev in p.events(sid):
        evs.append(ev)
        if ev.type == "custom_tool_use":
            p.send_tool_result(sid, ev.id, (answers or {}).get(ev.name, "ok"))
    return evs


DEF = AgentDefinition("engineer", "t", "You are a test agent.", [
    {"name": "submit_candidate", "description": "submit", "input_schema": {"type": "object", "properties": {
        "path": {"type": "string"}}, "required": ["path"]}}], web=False, effort="high")


def test_hermes_chatgpt_session(tmp_path, hermes_env, monkeypatch):
    monkeypatch.setenv("OPENAI_SECRET_FOR_TEST", "s3cr3t-value")  # Hermes and its shell must not inherit it

    def brain(body: dict[str, Any], tools: list[str]) -> list[dict[str, Any]]:
        n = len(_outs(body))
        if "STEER" in json.dumps(body["input"][-1:]):
            return [msg("Got the steer.")]
        if n == 0:
            return [msg("Checking the workspace."),
                    fc("terminal", {"command": "ls data && echo made > made.txt && echo $OPENAI_SECRET_FOR_TEST"}, "c1")]
        if n == 1:
            return [fc(_tool(tools, "submit_candidate"), {"path": "candidate"}, "c2")]
        return [msg("Done: submitted once.")]

    p, fake, proxy = _chatgpt(brain)
    ws = tmp_path / "ws"
    inp = tmp_path / "x.json"
    inp.write_text("{}")
    h = p.create_session(DEF, title="t", message=lambda h: f"Data in {h.data_root}", budget_usd=1.0,
                         inputs={"dev_labels.json": inp}, metadata={}, local_workspace=ws)
    try:
        evs = _collect(p, h.id, {"submit_candidate": "scored: 0.5"})
        assert evs[-1].type == "idle" and evs[-1].stop_reason == "end_turn", [(e.type, e.text) for e in evs]
        assert (ws / "made.txt").read_text().strip() == "made"  # the terminal ran in the workspace
        cu = [e for e in evs if e.type == "custom_tool_use"]
        assert len(cu) == 1 and cu[0].name == "submit_candidate" and cu[0].input == {"path": "candidate"}
        assert any(e.type == "tool_use" and e.name == "terminal" for e in evs)
        assert any(e.type == "message" and "submitted once" in (e.text or "") for e in evs)
        usage = [e for e in evs if e.type == "usage"][-1]
        assert usage.input["model_calls"] == p.calls(h.id)[0] >= 3 and p.cost_usd(h.id) == 0.0
        main = [b for b in fake.bodies if any(t.get("name", "").startswith("mcp__") for t in b.get("tools") or [])]
        assert all(b["store"] is False and b["stream"] is True and "previous_response_id" not in b for b in main)
        assert main[0]["model"] == MODEL and "You are a test agent." in main[0]["instructions"]
        result = {o["call_id"]: o["output"] for o in _outs(main[-1])}
        assert "scored: 0.5" in result["c2"] and "s3cr3t-value" not in result["c1"]

        p.send_message(h.id, "STEER: please stop here.")  # an idle session takes a new message as a new run
        evs = _collect(p, h.id)
        assert evs[-1].type == "idle" and any("Got the steer" in (e.text or "") for e in evs)
    finally:
        p.close(h.id)
        proxy.stop()
    s = p.sessions[h.id]
    assert s.proc is not None and s.proc.poll() is not None
    assert not s.profile.exists() and (ws / "hermes-gateway.log").is_file()  # profile dropped, its log kept


def test_hermes_chatgpt_call_cap(tmp_path, hermes_env, monkeypatch):
    monkeypatch.setenv("AUTOPIPE_CHATGPT_MAX_CALLS", "2")

    def brain(body: dict[str, Any], tools: list[str]) -> list[dict[str, Any]]:
        return [fc("terminal", {"command": "echo again"}, f"c{len(_outs(body))}")]  # never stops on its own

    p, fake, proxy = _chatgpt(brain)
    h = p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1.0, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")
    try:
        evs = _collect(p, h.id)
        assert evs[-1].type == "idle" and evs[-1].stop_reason == "budget_reached", [(e.type, e.text) for e in evs]
        assert "2 model calls" in evs[-1].text and p.calls(h.id) == (2, 2)
        n = len(fake.bodies)
        p.set_budget(h.id, 0)  # grants another block of calls
        p.send_message(h.id, "Carry on.")
        evs = _collect(p, h.id)
        assert evs[-1].stop_reason == "budget_reached" and len(fake.bodies) > n and p.calls(h.id)[0] == 4
    finally:
        p.close(h.id)
        proxy.stop()


def test_hermes_claude_session(tmp_path, hermes_env, monkeypatch):
    from autopipe import auth

    monkeypatch.setattr(auth, "has_credentials", lambda: True)

    def brain(body: dict[str, Any]) -> list[dict[str, Any]]:
        names = [t.get("name", "") for t in body.get("tools") or []]
        if not any(n.startswith("mcp__autopipe__") for n in names):
            return [text("Fake title")]
        n = sum(1 for m in body["messages"] if m["role"] == "user" and isinstance(m["content"], list)
                for b in m["content"] if isinstance(b, dict) and b.get("type") == "tool_result")
        if n == 0:
            return [text("Looking."), tool_use("terminal", {"command": "echo hi > claude.txt"}, "tu_1")]
        if n == 1:
            return [tool_use(_tool(names, "submit_candidate"), {"path": "candidate"}, "tu_2")]
        return [text("All done.")]

    fake = FakeAnthropic(brain, usage={"input_tokens": 10_000, "output_tokens": 1_000})
    proxy = ModelProxy(anthropic_client=anthropic_client(fake))
    p = HermesPlatform("claude", proxy=proxy)
    d = AgentDefinition("engineer", "claude-opus-5-5", "You are a test agent.", DEF.custom_tools, web=False,
                        effort="high")
    ws = tmp_path / "ws"
    h = p.create_session(d, title="t", message=lambda h: "go", budget_usd=5.0, inputs={}, metadata={},
                         local_workspace=ws)
    try:
        evs = _collect(p, h.id, {"submit_candidate": "scored: 0.7"})
        assert evs[-1].type == "idle" and evs[-1].stop_reason == "end_turn", [(e.type, e.text) for e in evs]
        assert (ws / "claude.txt").read_text().strip() == "hi"
        assert [e.input for e in evs if e.type == "custom_tool_use"] == [{"path": "candidate"}]
        main = [b for b in fake.bodies if any(t.get("name", "").startswith("mcp__") for t in b.get("tools") or [])]
        assert main and all(b["model"] == "claude-opus-5-5" for b in main)
        # metered at list price: $0.04 input + $0.02 output per call
        assert p.cost_usd(h.id) == pytest.approx(0.06 * len(fake.bodies))
        assert [e for e in evs if e.type == "usage"][-1].cost_usd == pytest.approx(p.cost_usd(h.id), abs=1e-6)
    finally:
        p.close(h.id)
        proxy.stop()


# ============================================================================== a full agentic run through Hermes
def _sh(path: str, content: str) -> str:
    return f"mkdir -p $(dirname {path}) && echo {base64.b64encode(content.encode()).decode()} | base64 -d > {path}"


CONSTANT = """import json, sys
from collections import Counter
labels = json.load(open('data/dev_labels.json'))
refs = Counter(json.dumps(x['reference'], sort_keys=True) for x in labels)
pred = json.loads(refs.most_common(1)[0][0])
if sys.argv[1] == 'empty':
    pred = {k: ([] if isinstance(v, list) else '') for k, v in pred.items()}
json.dump(pred, open('candidate/constant.json', 'w'))
"""
PREDICT = ("import json\nfrom pathlib import Path\n\nPRED = json.loads((Path(__file__).parent / "
           "'constant.json').read_text())\n\n\ndef predict(input_path, inputs):\n    return PRED\n")


def _run_brain(body: dict[str, Any], tools: list[str]) -> list[dict[str, Any]]:
    """Plays researcher and engineers through Hermes's real terminal and AutoPipe's MCP tools."""
    n = len(_outs(body))
    if any(t.endswith("submit_research") for t in tools):
        if n == 0:
            return [msg("Reading the brief."), fc(_tool(tools, "submit_research"), {
                "notes_md": "Scripted fake model (not ChatGPT, not Claude).",
                "candidates": [
                    {"id": "cand_empty", "family": "baseline", "title": "Empty output",
                     "approach": "Return an empty prediction for every input.", "hypothesis": "The metric's floor."},
                    {"id": "cand_majority", "family": "composition", "title": "Majority label",
                     "approach": "Return the most common dev label as a constant.",
                     "hypothesis": "Beats empty output on skewed labels."},
                    {"id": "cand_majority_b", "family": "composition", "title": "Majority label again",
                     "approach": "Same constant predictor, a second engineer.",
                     "hypothesis": "Checks that parallel engineers work."}]}, "r1")]
        return [msg("Research submitted.")]
    first = next(json.dumps(i) for i in body["input"] if isinstance(i, dict) and i.get("role") == "user")
    mode = "empty" if "cand_empty" in first else "majority"
    if n == 0:
        return [fc("terminal", {"command": _sh("candidate/predict.py", PREDICT) + " && " +
                                _sh("make_constant.py", CONSTANT) + f" && python3 make_constant.py {mode}"}, "e1")]
    if n == 1:
        return [fc(_tool(tools, "submit_candidate"), {"path": "candidate", "hypothesis": "constant"}, "e2")]
    if n == 2:
        return [fc(_tool(tools, "finish"), {"summary": "Submitted once."}, "e3")]
    return [msg("Finished.")]


@pytest.mark.slow
def test_agentic_run_on_hermes(tmp_path, hermes_env):
    p, fake, proxy = _chatgpt(_run_brain)
    d = EXAMPLES / "shelf_gap_detection"
    spec = yaml.safe_load((d / "task_spec.yaml").read_text())
    o = Orchestrator(platform=p)
    try:
        rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(d / "data"), task_spec=spec,
                                     gate_mode="auto", labels_dir=str(d / "labels"), research_mode="agentic",
                                     agent_provider="chatgpt", agent_harness="hermes"))
        o._set_opts(rid, build_wheel=False)
        state = o.drive(rid)
        assert state == RunState.completed, o.db.get_run(rid).get("error")
        agents = {a["candidate_id"]: a for a in o.db.list_agents(rid)}
        assert {a["platform"] for a in agents.values()} == {"hermes-chatgpt"}
        assert agents["cand_majority"]["status"] == agents["cand_empty"]["status"] == "finished"
        assert agents["cand_majority"]["data_json"]["model_calls"] >= 4
        exps = [e for e in o.db.list_experiments(rid) if e.status.value == "succeeded"]
        assert {e.candidate_id for e in exps} == {"cand_empty", "cand_majority", "cand_majority_b"}
        scores = {e.candidate_id: e for e in exps}
        assert scores["cand_majority"] != scores["cand_empty"]
        assert o._opts(o.db.get_run(rid))["agent_harness"] == "hermes"
        assert all(s.proc is None or s.proc.poll() is not None for s in p.sessions.values())  # gateways closed
    finally:
        for sid in list(p.sessions):
            p.close(sid)
        proxy.stop()

