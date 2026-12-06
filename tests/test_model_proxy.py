"""The local model proxy (Hermes harness), the MCP shim and Claude pricing. Fake upstreams only."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from typing import Any

import httpx
import pytest

from autopipe.research import mcp_shim
from autopipe.research.model_proxy import Meter, ModelProxy, shape_chatgpt_request
from autopipe.research.pricing import claude_cost
from tests.llm_fakes import FakeAnthropic, anthropic_client, text, tool_use
from tests.test_chatgpt import FakeModel, msg


class FakePlanAuth:
    def __init__(self) -> None:
        self.calls = 0

    def access_token(self) -> str:
        self.calls += 1
        return "plan-token"

    def signed_in(self) -> bool:
        return True


@pytest.fixture
def proxies():
    made: list[ModelProxy] = []
    yield made
    for p in made:
        p.stop()


def _proxy(proxies, **kw: Any) -> ModelProxy:
    p = ModelProxy(**kw)
    p.start()
    proxies.append(p)
    return p


def test_pricing():
    assert claude_cost("claude-opus-5-5", {"input_tokens": 1_000_000}) == pytest.approx(4.0)
    assert claude_cost("claude-opus-5-5", {"output_tokens": 1_000_000}) == pytest.approx(20.0)
    assert claude_cost("claude-opus-5", {"input_tokens": 1_000_000}) == pytest.approx(5.0)  # not the 5-5 price
    assert claude_cost("claude-opus-5-5", {"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.20)
    assert claude_cost("claude-opus-5-5", {"cache_creation_input_tokens": 1_000_000}) == pytest.approx(5.0)
    assert claude_cost("claude-opus-5-5", {"cache_creation_input_tokens": 1_000_000, "cache_creation": {
        "ephemeral_1h_input_tokens": 1_000_000, "ephemeral_5m_input_tokens": 0}}) == pytest.approx(8.0)
    assert claude_cost("claude-haiku-5-5", {"input_tokens": 50_000}) == pytest.approx(0.005)
    assert claude_cost("claude-haiku-5-5", {"input_tokens": 200_000}) == pytest.approx(0.10)
    assert claude_cost("some-new-model", {"input_tokens": 1_000_000}) == pytest.approx(10.0)  # never undercount


def test_shape_chatgpt_request():
    body = {"model": "m", "store": True, "stream": False, "previous_response_id": "r1", "temperature": 0.2,
            "max_output_tokens": 10, "metadata": {"a": 1}, "user": "u", "prompt_cache_retention": "24h",
            "include": ["reasoning.encrypted_content"], "instructions": "Base.",
            "input": [{"role": "system", "content": "Extra rule."},
                      {"type": "reasoning", "id": "rs_1", "encrypted_content": "x"},
                      {"type": "message", "id": "msg_1", "role": "assistant", "content": [{"type": "output_text",
                                                                                          "text": "hi"}]},
                      {"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "t", "arguments": "{}"}],
            "tools": [{"type": "function", "name": "t"}, {"type": "image_generation"}, {"type": "web_search"}],
            "parallel_tool_calls": True, "prompt_cache_key": "k"}
    b = shape_chatgpt_request(body)
    assert b["store"] is False and b["stream"] is True
    for k in ("previous_response_id", "temperature", "max_output_tokens", "metadata", "user",
              "prompt_cache_retention", "include"):
        assert k not in b
    assert b["instructions"] == "Base.\n\nExtra rule."
    assert [i.get("type") for i in b["input"]] == ["message", "function_call"]
    assert not any("id" in i for i in b["input"])
    assert [t["type"] for t in b["tools"]] == ["function", "web_search"]
    assert shape_chatgpt_request({"input": "hello"})["input"] == [{"role": "user", "content": "hello"}]


def test_proxy_rejects_unknown_keys(proxies):
    p = _proxy(proxies, chatgpt_auth=FakePlanAuth())
    r = httpx.post(f"{p.url}/chatgpt/v1/responses", json={}, headers={"Authorization": "Bearer nope"})
    assert r.status_code == 401
    assert p._server.server_address[0] == "127.0.0.1"  # type: ignore[union-attr]


def test_proxy_chatgpt_forwards_meters_and_caps(proxies):
    fake = FakeModel(lambda body: [msg("hello")])
    auth = FakePlanAuth()
    p = _proxy(proxies, chatgpt_auth=auth, openai_transport=httpx.MockTransport(fake.handler))
    blocked: list[str] = []
    m = Meter("chatgpt", max_calls=2, on_block=blocked.append)
    key = p.register(m)
    h = {"Authorization": f"Bearer {key}"}
    body = {"model": "gpt-test-model", "input": "hi", "store": True, "previous_response_id": "x", "temperature": 1}
    for _ in range(2):
        r = httpx.post(f"{p.url}/chatgpt/v1/responses", json=body, headers=h, timeout=10)
        assert r.status_code == 200 and "response.completed" in r.text
    sent = fake.bodies[0]
    assert sent["store"] is False and sent["stream"] is True and "previous_response_id" not in sent
    assert "temperature" not in sent and fake.auth_headers[0] == "Bearer plan-token"
    assert m.model_calls == 2 and m.input_tokens == 20 and blocked == ["budget"]
    r = httpx.post(f"{p.url}/chatgpt/v1/responses", json=body, headers=h, timeout=10)
    assert r.status_code == 400 and r.json()["error"]["code"] == "autopipe_budget" and len(fake.bodies) == 2
    m.max_calls = 5
    m.unblock()
    assert httpx.post(f"{p.url}/chatgpt/v1/responses", json=body, headers=h, timeout=10).status_code == 200
    models = httpx.get(f"{p.url}/chatgpt/v1/models", headers=h, timeout=10).json()
    assert [x["id"] for x in models["data"]] == ["gpt-test-model"]


def test_proxy_chatgpt_usage_limit_blocks(proxies):
    fake = FakeModel(lambda body: httpx.Response(429, json={"error": {
        "code": "subscription_sharing_usage_limit_exceeded", "message": "limit"}}))
    p = _proxy(proxies, chatgpt_auth=FakePlanAuth(), openai_transport=httpx.MockTransport(fake.handler))
    blocked: list[str] = []
    m = Meter("chatgpt", max_calls=10, on_block=blocked.append)
    key = p.register(m)
    r = httpx.post(f"{p.url}/chatgpt/v1/responses", json={"model": "x", "input": "hi"},
                   headers={"Authorization": f"Bearer {key}"}, timeout=10)
    assert r.status_code == 429 and blocked == ["plan_limit"] and m.blocked == "plan_limit"


def test_proxy_anthropic_streams_meters_and_refuses(proxies):
    fake = FakeAnthropic(lambda body: [text("hi"), tool_use("terminal", {"command": "ls"}, "tu_1")],
                         usage={"input_tokens": 100_000, "output_tokens": 50_000})
    p = _proxy(proxies, anthropic_client=anthropic_client(fake))
    blocked: list[str] = []
    m = Meter("claude", budget_usd=1.5, on_block=blocked.append)
    key = p.register(m)
    h = {"x-api-key": key, "anthropic-version": "2023-06-01", "anthropic-beta": "some-beta-2026"}
    body = {"model": "claude-opus-5-5", "max_tokens": 1000, "stream": True, "system": "sys",
            "messages": [{"role": "user", "content": "hi"}], "tools": [], "temperature": 0.5}
    r = httpx.post(f"{p.url}/anthropic/v1/messages", json=body, headers=h, timeout=10)
    assert r.status_code == 200 and "message_stop" in r.text and '"partial_json"' in r.text
    sent = fake.bodies[0]
    assert sent["stream"] is True and sent["system"] == "sys" and sent["temperature"] == 0.5  # passed through
    cred = fake.headers[0].get("x-api-key") or fake.headers[0].get("authorization", "")
    assert cred.endswith("sk-ant-test-not-real") and key not in str(fake.headers[0])  # never the proxy key
    assert "some-beta-2026" in fake.headers[0].get("anthropic-beta", "")
    assert m.cost_usd == pytest.approx(0.4 + 1.0) and m.model_calls == 1 and not blocked  # $0.40 in + $1.00 out
    body["stream"] = False
    r = httpx.post(f"{p.url}/anthropic/v1/messages", json=body, headers=h, timeout=10)
    assert r.status_code == 200 and r.json()["content"][0]["text"] == "hi"
    assert m.cost_usd == pytest.approx(2.8) and blocked == ["budget"]
    r = httpx.post(f"{p.url}/anthropic/v1/messages", json=body, headers=h, timeout=10)
    assert r.status_code == 400 and "budget" in r.json()["error"]["message"] and len(fake.bodies) == 2
    assert httpx.get(f"{p.url}/anthropic/v1/models", headers=h, timeout=10).json()["data"][0]["id"] == \
        "claude-opus-5-5"


def test_proxy_anthropic_passes_errors_through(proxies):
    import httpx2

    fake = FakeAnthropic(lambda body: httpx2.Response(400, json={
        "type": "error", "error": {"type": "invalid_request_error", "message": "bad thing"}}))
    p = _proxy(proxies, anthropic_client=anthropic_client(fake))
    key = p.register(Meter("claude", budget_usd=5))
    r = httpx.post(f"{p.url}/anthropic/v1/messages", headers={"x-api-key": key}, timeout=10,
                   json={"model": "claude-opus-5-5", "max_tokens": 10, "stream": True,
                         "messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 400 and r.json()["error"]["message"] == "bad thing"


def _rpc(proc: subprocess.Popen[str], msg: dict[str, Any]) -> dict[str, Any]:
    assert proc.stdin and proc.stdout
    proc.stdin.write(json.dumps(msg) + "\n")
    proc.stdin.flush()
    return json.loads(proc.stdout.readline())


def test_mcp_shim_forwards_tools_to_the_supervisor(proxies):
    p = _proxy(proxies)
    seen: list[tuple[str, dict[str, Any]]] = []
    release = threading.Event()

    def on_tool(name: str, args: dict[str, Any]) -> str:
        seen.append((name, args))
        if name == "slow":
            release.wait(10)
        return f"scored {args.get('path')}"

    m = Meter("claude", tools=[{"name": "submit_candidate", "description": "d", "inputSchema": {"type": "object"}},
                               {"name": "slow", "description": "d", "inputSchema": {"type": "object"}}],
              on_tool=on_tool)
    key = p.register(m)
    env = {"PATH": os.environ["PATH"], "AUTOPIPE_TOOLS_URL": p.url, "AUTOPIPE_TOOLS_KEY": key}
    proc = subprocess.Popen([sys.executable, "-I", mcp_shim.__file__], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True, env=env)
    try:
        init = _rpc(proc, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                           "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
        assert init["result"]["serverInfo"]["name"] == "autopipe"
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n")  # type: ignore[union-attr]
        assert _rpc(proc, {"jsonrpc": "2.0", "id": 2, "method": "server/discover"})["error"]["code"] == -32601
        tools = _rpc(proc, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
        assert [t["name"] for t in tools] == ["submit_candidate", "slow"]
        # a long call does not block pings
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call",  # type: ignore[union-attr]
                                     "params": {"name": "slow", "arguments": {"path": "a"}}}) + "\n")
        proc.stdin.flush()  # type: ignore[union-attr]
        time.sleep(0.3)
        assert _rpc(proc, {"jsonrpc": "2.0", "id": 5, "method": "ping"})["id"] == 5
        release.set()
        slow = json.loads(proc.stdout.readline())  # type: ignore[union-attr]
        assert slow["id"] == 4 and slow["result"]["content"][0]["text"] == "scored a"
        r = _rpc(proc, {"jsonrpc": "2.0", "id": 6, "method": "tools/call",
                        "params": {"name": "submit_candidate", "arguments": {"path": "candidate"}}})
        assert r["result"] == {"content": [{"type": "text", "text": "scored candidate"}], "isError": False}
        r = _rpc(proc, {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "nope"}})
        assert r["result"]["isError"] is True
        assert seen[0] == ("slow", {"path": "a"})
    finally:
        proc.kill()


# ------------------------------------------------------------------------------------------ harness selection
def test_harness_choice_is_validated(monkeypatch):
    from autopipe.research.platform import default_platform

    for provider, harness, words in (("chatgpt", "managed", "Claude only"), ("claude", "loop", "ChatGPT only"),
                                     ("claude", "nope", "unknown agent harness")):
        with pytest.raises(RuntimeError, match=words):
            default_platform(provider, harness)
    monkeypatch.delenv("AUTOPIPE_OFFLINE")
    with pytest.raises(RuntimeError, match="hermes-setup"):  # not installed here
        default_platform("chatgpt", "hermes")


def test_default_harness_picks_hermes_only_when_it_can_run(tmp_path, monkeypatch):
    from autopipe.research import hermes_platform, platform

    assert platform._hermes_ready() is False  # no hermes binary
    fake_bin = tmp_path / "hermes"
    fake_bin.write_text("#!/bin/sh\n")
    monkeypatch.setenv("AUTOPIPE_HERMES_BIN", str(fake_bin))
    monkeypatch.setenv("AUTOPIPE_HERMES_HOME", str(tmp_path / "hh"))
    assert platform._hermes_ready() is False  # not prepared by `autopipe hermes-setup`
    (tmp_path / "hh" / "installs").mkdir(parents=True)
    monkeypatch.setattr(hermes_platform, "_docker_ok", lambda: False)
    assert platform._hermes_ready() is False  # no docker daemon and no explicit local sandbox
    with pytest.raises(RuntimeError, match="no docker daemon"):
        hermes_platform.HermesPlatform("chatgpt", proxy=ModelProxy(chatgpt_auth=FakePlanAuth())).check()
    monkeypatch.setattr(hermes_platform, "_docker_ok", lambda: True)
    assert platform._hermes_ready() is True
    monkeypatch.setenv("AUTOPIPE_HERMES_SANDBOX", "local")
    monkeypatch.setattr(hermes_platform, "_docker_ok", lambda: False)
    assert platform._hermes_ready() is True
    hermes_platform.HermesPlatform("chatgpt", proxy=ModelProxy(chatgpt_auth=FakePlanAuth())).check()


def test_cli_takes_the_harness():
    from autopipe.cli import build_parser

    a = build_parser().parse_args(["new", "--description", "x", "--data", "d", "--research", "agentic",
                                   "--agents", "chatgpt", "--harness", "hermes"])
    assert (a.agents, a.harness) == ("chatgpt", "hermes")
    assert build_parser().parse_args(["hermes-setup", "--bin", "/x/hermes"]).bin == "/x/hermes"
