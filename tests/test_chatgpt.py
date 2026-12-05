"""Sign in with ChatGPT + the ChatGPT agent platform, against fake OpenAI endpoints (never the real service)."""

from __future__ import annotations

import base64
import hashlib
import json
import stat
import threading
import time
from collections import Counter
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx
import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient

from autopipe.chatgpt_auth import (
    PLAN_SCOPE,
    REGISTRATION_CLIENT_ID,
    SCOPE,
    ChatGPTAuth,
    ChatGPTAuthError,
    SignInRequired,
)
from autopipe.contracts import RunCreate, RunState
from autopipe.orchestrator.engine import Orchestrator
from autopipe.research.chatgpt_platform import ChatGPTPlatform, LocalShell, ResponsesClient
from autopipe.research.platform import AgentDefinition
from tests.conftest import EXAMPLES

ISS = "https://auth.openai.com"
ISSUED = "oaiapp_test123"


class FakeOpenAIAuth:
    """auth.openai.com stand-in: discovery, JWKS, token and revocation endpoints."""

    def __init__(self) -> None:
        self.key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(self.key.public_key()))
        self.jwks = {"keys": [{**jwk, "kid": "k1", "alg": "RS256", "use": "sig"}]}
        self.codes: dict[str, dict[str, Any]] = {}
        self.token_calls: list[dict[str, str]] = []
        self.revoked: list[dict[str, str]] = []
        self.n = 0
        self.refresh_error: str | None = None
        self.scope = SCOPE

    def id_token(self, aud: str, nonce: str | None) -> str:
        claims = {"iss": ISS, "aud": aud, "sub": "user-1", "email": "person@example.com",
                  "exp": int(time.time()) + 3600, "iat": int(time.time())}
        if nonce:
            claims["nonce"] = nonce
        return jwt.encode(claims, self.key, algorithm="RS256", headers={"kid": "k1"})

    def issue_code(self, nonce: str, challenge: str) -> str:
        code = f"code{len(self.codes)}"
        self.codes[code] = {"nonce": nonce, "challenge": challenge}
        return code

    def handler(self, req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if url.endswith("/.well-known/openid-configuration"):
            return httpx.Response(200, json={"issuer": ISS, "jwks_uri": f"{ISS}/.well-known/jwks.json",
                                             "revocation_endpoint": f"{ISS}/oauth/revoke"})
        if url.endswith("/.well-known/jwks.json"):
            return httpx.Response(200, json=self.jwks)
        form = {k: v[0] for k, v in parse_qs(req.content.decode()).items()}
        if url.endswith("/oauth/revoke"):
            self.revoked.append(form)
            return httpx.Response(200, json={})
        if url.endswith("/api/accounts/oauth/token"):
            self.token_calls.append(form)
            self.n += 1
            if form["grant_type"] == "authorization_code":
                c = self.codes.pop(form["code"], None)
                ch = base64.urlsafe_b64encode(hashlib.sha256(form["code_verifier"].encode()).digest()).rstrip(b"=")
                if c is None or ch.decode() != c["challenge"]:
                    return httpx.Response(400, json={"error": "invalid_grant"})
                nonce = c["nonce"]
            else:
                if self.refresh_error:
                    return httpx.Response(400, json={"error": self.refresh_error})
                nonce = None
            return httpx.Response(200, json={
                "access_token": f"at{self.n}", "refresh_token": f"rt{self.n}", "token_type": "Bearer",
                "expires_in": 3600, "scope": self.scope, "id_token": self.id_token(form["client_id"], nonce)})
        return httpx.Response(404)


@pytest.fixture
def fake() -> FakeOpenAIAuth:
    return FakeOpenAIAuth()


def _auth(tmp_path: Path, fake: FakeOpenAIAuth) -> ChatGPTAuth:
    return ChatGPTAuth(home=tmp_path / "home", transport=httpx.MockTransport(fake.handler))


def _sign_in(a: ChatGPTAuth, fake: FakeOpenAIAuth, client_id: str | None = ISSUED, **extra: str) -> httpx.Response:
    p = a.start_sign_in(port=0)
    q = {k: v[0] for k, v in parse_qs(urlparse(p.authorize_url).query).items()}
    code = fake.issue_code(q["nonce"], q["code_challenge"])
    params = {"code": code, "state": q["state"], **({"client_id": client_id} if client_id else {}), **extra}
    return httpx.get(p.redirect_uri, params=params, timeout=10)


def test_first_sign_in_registers_and_stores_tokens(tmp_path, fake):
    a = _auth(tmp_path, fake)
    p = a.start_sign_in(port=0)
    u = urlparse(p.authorize_url)
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    assert u.netloc == "auth.openai.com" and u.path == "/api/accounts/authorize"
    assert q["client_id"] == REGISTRATION_CLIENT_ID and q["agent_name_hint"] == "AutoPipe"
    assert q["scope"] == SCOPE and PLAN_SCOPE in q["scope"].split()
    assert q["resource"] == "https://api.openai.com/v1" and q["response_type"] == "code"
    assert q["code_challenge_method"] == "S256" and q["ext_agent_host_id"] == a.host_id()
    assert p.redirect_uri.startswith("http://127.0.0.1:") and p.redirect_uri.endswith("/auth/callback")
    assert "id_token_hint" not in q

    code = fake.issue_code(q["nonce"], q["code_challenge"])
    bad = httpx.get(p.redirect_uri, params={"code": code, "state": "forged", "client_id": ISSUED}, timeout=10)
    assert bad.status_code == 400 and not p.done.is_set()  # a forged callback does not end the attempt
    ok = httpx.get(p.redirect_uri, params={"code": code, "state": q["state"], "client_id": ISSUED}, timeout=10)
    assert ok.status_code == 200 and "person@example.com" in ok.text
    st = a.wait(5)
    assert st["signed_in"] and st["plan_usage"] and st["email"] == "person@example.com"
    assert "access_token" not in json.dumps(st) and "at1" not in json.dumps(st)

    exch = fake.token_calls[0]
    assert exch["client_id"] == ISSUED and exch["redirect_uri"] == p.redirect_uri and "client_secret" not in exch
    assert a.client_id() == ISSUED
    for f in ("credentials.json", "registration.json", "host_id"):
        mode = stat.S_IMODE((a.dir / f).stat().st_mode)
        assert mode == 0o600, (f, oct(mode))
    assert stat.S_IMODE(a.dir.stat().st_mode) == 0o700
    c = a.credentials()
    assert c and c["refresh_token"] == "rt1" and c["subject"] == "user-1" and c["client_id"] == ISSUED
    assert a.access_token() == "at1"


def test_registration_without_client_id_or_denied_fails(tmp_path, fake):
    a = _auth(tmp_path, fake)
    r = _sign_in(a, fake, client_id=None)
    assert r.status_code == 400
    with pytest.raises(ChatGPTAuthError, match="registering"):
        a.wait(5)
    assert a.client_id() is None and a.credentials() is None
    r = _sign_in(a, fake, client_id=None, error="access_denied")
    with pytest.raises(ChatGPTAuthError, match="cancelled"):
        a.wait(5)


def test_returning_sign_in_uses_issued_client_and_rejects_another(tmp_path, fake):
    a = _auth(tmp_path, fake)
    _sign_in(a, fake)
    a.wait(5)
    host = a.host_id()
    p = a.start_sign_in(port=0)
    q = {k: v[0] for k, v in parse_qs(urlparse(p.authorize_url).query).items()}
    assert q["client_id"] == ISSUED and "agent_name_hint" not in q and q["ext_agent_host_id"] == host
    assert q["id_token_hint"] and q["login_hint"] == "person@example.com"
    a.cancel()
    r = _sign_in(a, fake, client_id="oaiapp_someone_else")
    assert r.status_code == 400
    with pytest.raises(ChatGPTAuthError, match="different app registration"):
        a.wait(5)


def test_refresh_rotates_and_dead_refresh_requires_sign_in(tmp_path, fake):
    a = _auth(tmp_path, fake)
    _sign_in(a, fake)
    a.wait(5)
    c = a.credentials()
    assert c is not None
    c["saved_at"] = time.time() - 4000  # expired
    (a.dir / "credentials.json").write_text(json.dumps(c))
    tok = a.access_token()
    assert tok == "at2" and a.credentials()["refresh_token"] == "rt2"  # type: ignore[index]
    ref = fake.token_calls[-1]
    assert ref == {"grant_type": "refresh_token", "client_id": ISSUED, "refresh_token": "rt1",
                   "resource": "https://api.openai.com/v1"}

    fake.refresh_error = "refresh_token_reused"
    with pytest.raises(SignInRequired):
        a.refresh()
    assert a.credentials() is None and a.client_id() == ISSUED  # tokens cleared, registration kept


def test_concurrent_refreshes_are_serialised(tmp_path, fake):
    a = _auth(tmp_path, fake)
    _sign_in(a, fake)
    a.wait(5)
    c = a.credentials()
    c["saved_at"] = time.time() - 4000  # type: ignore[index]
    (a.dir / "credentials.json").write_text(json.dumps(c))
    before = len(fake.token_calls)
    out: list[str] = []
    ts = [threading.Thread(target=lambda: out.append(a.access_token())) for _ in range(5)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert len(fake.token_calls) - before == 1 and set(out) == {"at2"}


def test_no_plan_scope_means_no_plan_usage(tmp_path, fake):
    fake.scope = "openid profile email offline_access resource.invoke"
    a = _auth(tmp_path, fake)
    _sign_in(a, fake)
    st = a.wait(5)
    assert st["signed_in"] and not st["plan_usage"] and "warning" in st and not a.signed_in()


def test_sign_out_revokes(tmp_path, fake):
    a = _auth(tmp_path, fake)
    _sign_in(a, fake)
    a.wait(5)
    a.sign_out()
    assert a.credentials() is None and not a.status()["signed_in"]
    assert fake.revoked == [{"token": "rt1", "token_type_hint": "refresh_token", "client_id": ISSUED}]


def test_api_auth_status_and_start(monkeypatch):
    from autopipe import chatgpt_auth
    from autopipe.api.app import create_app

    started: list[Any] = []
    monkeypatch.setattr(chatgpt_auth.ChatGPTAuth, "start_sign_in",
                        lambda self, port=None, open_browser=False: started.append(1) or type(
                            "P", (), {"authorize_url": "https://auth.openai.com/x", "redirect_uri": "r"})())
    c = TestClient(create_app(inline_worker=False))
    st = c.get("/auth/status").json()
    assert st["chatgpt"]["signed_in"] is False and st["providers"] == {"claude": False, "chatgpt": False}
    r = c.post("/auth/chatgpt/start")
    assert r.status_code == 200 and r.json()["authorize_url"].startswith("https://auth.openai.com/") and started


# ============================================================================================ the agent platform
def _sse(items: list[dict[str, Any]]) -> bytes:
    out = []
    for i, it in enumerate(items):
        out.append(f"event: response.output_item.done\ndata: {json.dumps({'type': 'response.output_item.done', 'output_index': i, 'item': it})}\n\n")
    done = {"type": "response.completed", "response": {"id": "resp_x", "status": "completed", "output": items,
                                                        "usage": {"input_tokens": 10, "output_tokens": 5}}}
    out.append(f"event: response.completed\ndata: {json.dumps(done)}\n\n")
    return "".join(out).encode()


def fc(name: str, args: dict[str, Any], cid: str) -> dict[str, Any]:
    return {"type": "function_call", "id": f"fc_{cid}", "call_id": cid, "name": name, "arguments": json.dumps(args),
            "status": "completed"}


def msg(text: str) -> dict[str, Any]:
    return {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}]}


REASONING = {"type": "reasoning", "id": "rs_1", "summary": []}


class FakeModel:
    """api.openai.com stand-in. `brain(body)` returns output items or an httpx.Response (an error)."""

    def __init__(self, brain: Any):
        self.brain = brain
        self.bodies: list[dict[str, Any]] = []
        self.auth_headers: list[str] = []
        self.lock = threading.Lock()

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"slug": "gpt-hidden", "visibility": "hidden"},
                                                      {"slug": "gpt-test-model", "visibility": "list"}]})
        body = json.loads(req.content)
        with self.lock:
            self.bodies.append(body)
            self.auth_headers.append(req.headers.get("authorization", ""))
            out = self.brain(body)
        if isinstance(out, httpx.Response):
            return out
        return httpx.Response(200, content=_sse(out), headers={"content-type": "text/event-stream"})


def _signed_in_auth(tmp_path: Path) -> ChatGPTAuth:
    a = ChatGPTAuth(home=tmp_path / "home")
    a._save_client_id(ISSUED)
    a._save_credentials({"email": "person@example.com", "subject": "user-1", "client_id": ISSUED,
                         "access_token": "plan-token", "refresh_token": "rt", "expires_in": 3600,
                         "saved_at": time.time(), "scopes": SCOPE, "id_token": ""})
    return a


def _platform(tmp_path: Path, brain: Any) -> tuple[ChatGPTPlatform, FakeModel]:
    m = FakeModel(brain)
    a = _signed_in_auth(tmp_path)
    p = ChatGPTPlatform(a, client=ResponsesClient(a, transport=httpx.MockTransport(m.handler)),
                        shell_factory=LocalShell, retry_base_s=0.01)
    return p, m


def _n_outputs(body: dict[str, Any]) -> int:
    return sum(1 for i in body["input"] if i.get("type") == "function_call_output")


def _collect(p: ChatGPTPlatform, sid: str, answers: dict[str, str] | None = None) -> list[Any]:
    evs = []
    for ev in p.events(sid):
        evs.append(ev)
        if ev.type == "custom_tool_use":
            p.send_tool_result(sid, ev.id, (answers or {}).get(ev.name, "ok"))
    return evs


DEF = AgentDefinition("engineer", "t", "You are a test agent.", [
    {"name": "submit_thing", "description": "submit", "input_schema": {"type": "object", "properties": {
        "path": {"type": "string"}}, "required": ["path"]}}], web=True, effort="high")


def test_platform_runs_tools_and_custom_tools(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_SECRET_FOR_TEST", "s3cr3t-value")  # the agent's shell must not inherit it
    def brain(body: dict[str, Any]) -> Any:
        n = _n_outputs(body)
        if n and body["input"][-1].get("role") == "user":
            return [msg(f"Got your message ({n}).")]
        if n == 0:
            return [REASONING, msg("Writing the file."),
                    fc("write_file", {"path": "cand/predict.py", "content": "print('hi')\n"}, "c1"),
                    fc("bash", {"command": "python cand/predict.py && echo $OPENAI_SECRET_FOR_TEST"}, "c2")]
        if n == 2:
            return [fc("submit_thing", {"path": "cand"}, "c3")]
        return [msg("All done.")]

    p, m = _platform(tmp_path, brain)
    ws = tmp_path / "ws"
    inp = tmp_path / "x.json"
    inp.write_text("{}")
    h = p.create_session(DEF, title="t", message=lambda h: f"Data in {h.data_root}", budget_usd=1.0,
                         inputs={"dev_labels.json": inp}, metadata={}, local_workspace=ws)
    assert (ws / "data" / "dev_labels.json").exists() and h.submit == "path"
    evs = _collect(p, h.id, {"submit_thing": "scored: 0.5"})
    types = [e.type for e in evs]
    assert types[-1] == "idle" and evs[-1].stop_reason == "end_turn"
    assert [e.text for e in evs if e.type == "message"] == ["Writing the file.", "All done."]
    cu = [e for e in evs if e.type == "custom_tool_use"]
    assert len(cu) == 1 and cu[0].id == "c3" and cu[0].input == {"path": "cand"}
    assert (ws / "cand" / "predict.py").read_text() == "print('hi')\n"
    assert p.cost_usd(h.id) == 0.0 and p.calls(h.id)[0] == 3

    b0, b1, b2 = m.bodies[:3]
    assert m.auth_headers[0] == "Bearer plan-token"
    assert b0["model"] == "gpt-test-model" and b0["store"] is False and b0["stream"] is True
    assert b0["instructions"].startswith("You are a test agent.") and b0["reasoning"] == {"effort": "high"}
    names = [t.get("name") or t["type"] for t in b0["tools"]]
    assert {"bash", "read_file", "write_file", "edit_file", "list_dir", "submit_thing", "web_search"} <= set(names)
    assert not any(i.get("role") == "system" for i in b0["input"])
    for forbidden in ("previous_response_id", "temperature", "max_output_tokens", "metadata", "user"):
        assert forbidden not in b0
    hist = b1["input"]
    assert not any(i.get("type") == "reasoning" for i in hist)  # reasoning items are not sent back
    assert not any("id" in i for i in hist)
    outs = {i["call_id"]: i["output"] for i in hist if i.get("type") == "function_call_output"}
    assert outs["c1"].startswith("wrote cand/predict.py")
    assert "hi" in outs["c2"] and "s3cr3t-value" not in outs["c2"]
    assert {i["call_id"]: i["output"] for i in b2["input"] if i.get("type") == "function_call_output"}["c3"] == \
        "scored: 0.5"

    p.send_message(h.id, "Please also add a README.")  # a steering message resumes an idle session
    evs = _collect(p, h.id)
    assert evs[-1].type == "idle" and any("Got your message" in e.text for e in evs)
    assert m.bodies[-1]["input"][-1] == {"role": "user", "content": "Please also add a README."}
    p.close(h.id)


def test_platform_confines_file_tools_to_the_workspace(tmp_path):
    secret = tmp_path / "outside.txt"
    secret.write_text("secret")

    def brain(body: dict[str, Any]) -> Any:
        if _n_outputs(body) == 0:
            return [fc("read_file", {"path": str(secret)}, "a"), fc("write_file", {"path": "../evil.txt",
                                                                                   "content": "x"}, "b")]
        return [msg("ok")]

    p, m = _platform(tmp_path, brain)
    h = p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")
    _collect(p, h.id)
    outs = [i["output"] for i in m.bodies[1]["input"] if i.get("type") == "function_call_output"]
    assert all(o.startswith("error: PermissionError") for o in outs) and not (tmp_path / "evil.txt").exists()
    p.close(h.id)


def test_usage_limit_pauses_and_a_budget_raise_resumes(tmp_path):
    state = {"limited": True}

    def brain(body: dict[str, Any]) -> Any:
        if state["limited"]:
            return httpx.Response(429, json={"error": {"code": "subscription_sharing_usage_limit_exceeded",
                                                       "message": "limit"}})
        return [msg("resumed")]

    p, m = _platform(tmp_path, brain)
    h = p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")
    evs = _collect(p, h.id)
    assert evs[-1].stop_reason == "budget_reached" and "chatgpt.com/settings/usage" in evs[-1].text
    state["limited"] = False
    p.set_budget(h.id, 2.0)
    evs = _collect(p, h.id)
    assert [e.text for e in evs if e.type == "message"] == ["resumed"]
    p.close(h.id)


def test_call_cap_and_unsupported_capability(tmp_path, monkeypatch):
    monkeypatch.setenv("AUTOPIPE_CHATGPT_MAX_CALLS", "2")

    def brain(body: dict[str, Any]) -> Any:
        if any(t.get("type") == "web_search" for t in body["tools"]):
            return httpx.Response(400, json={"error": {"code": "subscription_sharing_unsupported_capability",
                                                       "message": "no", "param": "tools[5].web_search"}})
        return [fc("list_dir", {}, f"l{_n_outputs(body)}")]

    p, m = _platform(tmp_path, brain)
    h = p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")
    evs = _collect(p, h.id)
    assert evs[-1].stop_reason == "budget_reached" and p.calls(h.id) == (2, 2)
    assert any(e.type == "other" and "web_search" in e.text for e in evs)
    assert not any(t.get("type") == "web_search" for t in m.bodies[-1]["tools"])
    usage = [e for e in evs if e.type == "usage"]
    assert usage[-1].cost_usd == 0.0 and usage[-1].input == {"model_calls": 2, "max_calls": 2}
    p.close(h.id)


def test_fatal_errors_end_the_session(tmp_path):
    p, _ = _platform(tmp_path, lambda b: httpx.Response(
        403, json={"error": {"code": "subscription_sharing_user_not_eligible", "message": "plan not eligible"}}))
    h = p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")
    evs = _collect(p, h.id)
    assert any(e.type == "error" and "not_eligible" in e.text for e in evs)
    assert evs[-1].stop_reason == "retries_exhausted"


def test_create_session_needs_plan_sign_in(tmp_path):
    p = ChatGPTPlatform(ChatGPTAuth(home=tmp_path / "home"), shell_factory=LocalShell)
    with pytest.raises(SignInRequired):
        p.create_session(DEF, title="t", message=lambda h: "go", budget_usd=1, inputs={}, metadata={},
                         local_workspace=tmp_path / "ws")


def test_agentic_chatgpt_provider_needs_sign_in(monkeypatch):
    monkeypatch.delenv("AUTOPIPE_OFFLINE")
    d = EXAMPLES / "shelf_gap_detection"
    spec = yaml.safe_load((d / "task_spec.yaml").read_text())
    with pytest.raises(ValueError, match="autopipe login --chatgpt"):
        Orchestrator().create_run(RunCreate(description="x", data_dir=str(d / "data"), task_spec=spec,
                                            research_mode="agentic", agent_provider="chatgpt"))


# ============================================================================== a full run on a scripted model
def _run_brain(body: dict[str, Any]) -> Any:
    """Plays researcher and engineer through the real tools: reads the dev labels with bash, writes a constant
    predictor with write_file, submits it, then finishes."""
    n = _n_outputs(body)
    outs = [i for i in body["input"] if i.get("type") == "function_call_output"]
    tools = {t.get("name") for t in body["tools"]}
    if "submit_research" in tools:
        if n == 0:
            return [msg("Reading the brief."), fc("submit_research", {
                "notes_md": "Scripted fake model (not ChatGPT).",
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
    first = body["input"][0]["content"]
    if n == 0:
        return [fc("bash", {"command": "cat data/dev_labels.json"}, "e1")]
    if n == 1:
        labels = json.loads(outs[0]["output"])
        refs = Counter(json.dumps(x["reference"], sort_keys=True) for x in labels)
        pred = json.loads(refs.most_common(1)[0][0])
        if "cand_empty" in first:
            pred = {k: ([] if isinstance(v, list) else "") for k, v in pred.items()}
        code = ("import json\nfrom pathlib import Path\n\nPRED = json.loads((Path(__file__).parent / "
                "'constant.json').read_text())\n\n\ndef predict(input_path, inputs):\n    return PRED\n")
        return [fc("write_file", {"path": "candidate/predict.py", "content": code}, "e2"),
                fc("write_file", {"path": "candidate/constant.json", "content": json.dumps(pred)}, "e3")]
    if n == 3:
        return [fc("submit_candidate", {"path": "candidate", "hypothesis": "constant prediction"}, "e4")]
    if n == 4:
        return [fc("finish", {"summary": "Submitted once."}, "e5")]
    return [msg("Finished.")]


def test_agentic_run_on_chatgpt_platform(tmp_path, monkeypatch):
    """The whole agentic pipeline (research, engineers, scoring, Gate 2, export) driven by the ChatGPT loop."""
    p, m = _platform(tmp_path, _run_brain)
    d = EXAMPLES / "shelf_gap_detection"
    spec = yaml.safe_load((d / "task_spec.yaml").read_text())
    o = Orchestrator(platform=p)
    rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(d / "data"), task_spec=spec,
                                 gate_mode="auto", labels_dir=str(d / "labels"), research_mode="agentic",
                                 agent_provider="chatgpt"))
    o._set_opts(rid, build_wheel=False)
    state = o.drive(rid)
    assert state == RunState.completed, o.db.get_run(rid).get("error")
    agents = {a["candidate_id"]: a for a in o.db.list_agents(rid)}
    assert {a["platform"] for a in agents.values()} == {"chatgpt"}
    assert agents["cand_majority"]["status"] == agents["cand_empty"]["status"] == "finished"
    assert agents["cand_majority"]["cost_usd"] == 0.0
    assert agents["cand_majority"]["data_json"]["model_calls"] == 5
    exps = [e for e in o.db.list_experiments(rid) if e.status.value == "succeeded"]
    assert {e.candidate_id for e in exps} == {"cand_empty", "cand_majority", "cand_majority_b"}
    assert all(b["store"] is False for b in m.bodies)
    assert o._opts(o.db.get_run(rid))["agent_provider"] == "chatgpt"
