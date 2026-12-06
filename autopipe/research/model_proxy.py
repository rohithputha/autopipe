"""Local model proxy between a local agent harness (Hermes) and the model providers (decision 0018).

The harness never sees a real credential. It gets a per-session key for this proxy, which listens on 127.0.0.1
only, and the proxy:

* authenticates upstream with AutoPipe's own sign-ins: the Anthropic SDK's credential chain for Claude
  (`autopipe login`, ANTHROPIC_API_KEY, ...) and "Continue with ChatGPT" for the ChatGPT plan;
* reshapes ChatGPT requests to what plan sharing accepts (store=false, streaming, no stored-state fields, no
  reasoning replay, no item ids, no system-role messages);
* meters every call (Claude: estimated USD from token usage; ChatGPT: model calls) and refuses calls once a
  session's budget is used, so budgets stay hard even though the harness has none;
* serves the session's AutoPipe tools to the harness's MCP shim (`mcp_shim.py`) and hands calls to the supervisor.

Routes (all need `Authorization: Bearer <session key>` or `x-api-key: <session key>`):
  POST /anthropic/v1/messages, POST /anthropic/v1/messages/count_tokens, GET /anthropic/v1/models
  POST /chatgpt/v1/responses, GET /chatgpt/v1/models
  POST /tools/list, POST /tools/call
"""

from __future__ import annotations

import contextlib
import hmac
import inspect
import json
import logging
import secrets
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx

from autopipe.research.pricing import claude_cost

log = logging.getLogger(__name__)

OPENAI_BASE = "https://api.openai.com/v1"
# request fields ChatGPT plan sharing does not accept (plus stored-state fields: store=false means no server state)
CHATGPT_DROP = {"background", "conversation", "max_output_tokens", "max_tool_calls", "metadata", "moderation",
                "multi_agent", "prompt", "prompt_cache_retention", "safety_identifier", "temperature",
                "top_logprobs", "top_p", "truncation", "user", "previous_response_id", "service_tier",
                "context_management"}
CHATGPT_TOOL_TYPES = {"function", "custom", "web_search", "web_search_preview"}
USAGE_LIMIT_CODES = {"subscription_sharing_usage_limit_exceeded"}


@dataclass
class Meter:
    """One agent session's account at the proxy."""

    provider: str  # claude | chatgpt
    budget_usd: float | None = None  # claude
    max_calls: int | None = None  # chatgpt
    cost_usd: float = 0.0
    model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    blocked: str | None = None  # "budget" | "plan_limit": further model calls are refused
    tools: list[dict[str, Any]] = field(default_factory=list)  # MCP tool schemas (name, description, inputSchema)
    on_tool: Callable[[str, dict[str, Any]], str] | None = None
    on_block: Callable[[str], None] | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)

    def exhausted(self) -> bool:
        if self.provider == "chatgpt":
            return self.max_calls is not None and self.model_calls >= self.max_calls
        return self.budget_usd is not None and self.cost_usd >= self.budget_usd

    def block(self, why: str) -> None:
        first = self.blocked is None
        self.blocked = why
        if first and self.on_block:
            try:
                self.on_block(why)
            except Exception:
                log.exception("on_block failed")

    def unblock(self) -> None:
        self.blocked = None


class ModelProxy:
    def __init__(self, chatgpt_auth: Any = None, anthropic_client: Any = None, openai_base: str = OPENAI_BASE,
                 openai_transport: httpx.BaseTransport | None = None):
        self._chatgpt_auth = chatgpt_auth
        self._anthropic = anthropic_client
        self.openai_base = openai_base.rstrip("/")
        self.openai_transport = openai_transport
        self.sessions: dict[str, Meter] = {}
        self._server: ThreadingHTTPServer | None = None
        self._lock = threading.Lock()

    # -------------------------------------------------------------------------------------- lifecycle
    def start(self) -> str:
        with self._lock:
            if self._server is None:
                srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
                srv.daemon_threads = True
                srv.proxy = self  # type: ignore[attr-defined]
                threading.Thread(target=srv.serve_forever, name="autopipe-model-proxy", daemon=True).start()
                self._server = srv
        return self.url

    @property
    def url(self) -> str:
        assert self._server is not None, "proxy not started"
        return f"http://127.0.0.1:{self._server.server_address[1]}"

    def stop(self) -> None:
        with self._lock:
            if self._server is not None:
                self._server.shutdown()
                self._server.server_close()
                self._server = None

    def register(self, meter: Meter) -> str:
        key = "apx_" + secrets.token_urlsafe(32)
        self.sessions[key] = meter
        return key

    def unregister(self, key: str) -> None:
        self.sessions.pop(key, None)

    def meter_for(self, presented: str) -> Meter | None:
        for k, m in list(self.sessions.items()):
            if presented and hmac.compare_digest(k, presented):
                return m
        return None

    # -------------------------------------------------------------------------------------- upstreams
    def chatgpt_auth(self) -> Any:
        if self._chatgpt_auth is None:
            from autopipe.chatgpt_auth import default_auth

            self._chatgpt_auth = default_auth()
        return self._chatgpt_auth

    def anthropic(self) -> Any:
        if self._anthropic is None:
            import anthropic

            self._anthropic = anthropic.Anthropic(max_retries=2)  # the SDK's own credential chain
        return self._anthropic


# ================================================================================================ request shaping
def shape_chatgpt_request(body: dict[str, Any]) -> dict[str, Any]:
    """Make a Responses request acceptable to ChatGPT plan sharing."""
    b = {k: v for k, v in body.items() if k not in CHATGPT_DROP}
    b["store"], b["stream"] = False, True
    inc = [x for x in (b.get("include") or []) if "encrypted_content" not in str(x) and "logprob" not in str(x)]
    if inc:
        b["include"] = inc
    else:
        b.pop("include", None)
    extra_instructions: list[str] = []
    items: list[Any] = []
    raw = b.get("input")
    if isinstance(raw, str):
        raw = [{"role": "user", "content": raw}]
    for it in raw or []:
        if not isinstance(it, dict):
            continue
        if it.get("type") == "reasoning" or it.get("type") in ("item_reference",):
            continue
        if it.get("role") in ("system", "developer"):
            c = it.get("content")
            extra_instructions.append(c if isinstance(c, str) else " ".join(
                str(p.get("text", "")) for p in c or [] if isinstance(p, dict)))
            continue
        it = {k: v for k, v in it.items() if k != "id"}
        items.append(it)
    b["input"] = items
    if extra_instructions:
        b["instructions"] = "\n\n".join([b.get("instructions") or "", *extra_instructions]).strip()
    if b.get("tools"):
        b["tools"] = [t for t in b["tools"] if isinstance(t, dict) and t.get("type", "function") in CHATGPT_TOOL_TYPES]
        if not b["tools"]:
            b.pop("tools")
            b.pop("tool_choice", None)
            b.pop("parallel_tool_calls", None)
    return b


def _sse_events(chunks: Iterator[bytes]) -> Iterator[tuple[bytes, dict[str, Any] | None]]:
    """Pass bytes through unchanged while also yielding each parsed `data:` JSON payload."""
    buf = b""
    for chunk in chunks:
        buf += chunk
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            ev = None
            s = line.strip()
            if s.startswith(b"data:"):
                data = s[5:].strip()
                if data and data != b"[DONE]":
                    with contextlib.suppress(ValueError):
                        ev = json.loads(data)
            yield line + b"\n", ev
    if buf:
        yield buf, None


# ================================================================================================ HTTP
class _Handler(BaseHTTPRequestHandler):
    server: Any
    protocol_version = "HTTP/1.0"  # stream until close; no chunked encoding needed

    def log_message(self, format: str, *args: Any) -> None:  # requests carry prompts: never log them
        pass

    @property
    def proxy(self) -> ModelProxy:
        return self.server.proxy  # type: ignore[no-any-return]

    def _meter(self) -> Meter | None:
        key = self.headers.get("x-api-key") or ""
        auth = self.headers.get("Authorization") or ""
        if auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        return self.proxy.meter_for(key)

    def _json(self, status: int, obj: Any) -> None:
        data = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        try:
            v = json.loads(raw or b"{}")
        except ValueError:
            return {}
        return v if isinstance(v, dict) else {}

    def do_GET(self) -> None:  # noqa: N802
        m = self._meter()
        if m is None:
            self._json(401, {"error": {"type": "authentication_error", "message": "unknown proxy key"}})
            return
        if self.path.startswith("/anthropic/v1/models"):
            self._anthropic_models()
        elif self.path.startswith("/chatgpt/v1/models"):
            self._chatgpt_models()
        else:
            self._json(404, {"error": {"type": "not_found", "message": self.path}})

    def do_POST(self) -> None:  # noqa: N802
        m = self._meter()
        if m is None:
            self._json(401, {"error": {"type": "authentication_error", "message": "unknown proxy key"}})
            return
        path = self.path.split("?")[0]
        body = self._body()
        try:
            if path == "/tools/list":
                self._json(200, {"tools": m.tools})
            elif path == "/tools/call":
                self._tool_call(m, body)
            elif path == "/anthropic/v1/messages":
                self._anthropic_messages(m, body)
            elif path == "/anthropic/v1/messages/count_tokens":
                self._anthropic_count(body)
            elif path == "/chatgpt/v1/responses":
                self._chatgpt_responses(m, body)
            else:
                self._json(404, {"error": {"type": "not_found", "message": path}})
        except (BrokenPipeError, ConnectionResetError):
            pass

    # -------------------------------------------------------------------------------------- tools
    def _tool_call(self, m: Meter, body: dict[str, Any]) -> None:
        name, args = str(body.get("name", "")), body.get("arguments") or {}
        if m.on_tool is None or name not in {t["name"] for t in m.tools}:
            self._json(200, {"text": f"error: unknown tool {name}", "is_error": True})
            return
        try:
            out = m.on_tool(name, args if isinstance(args, dict) else {})
        except Exception as e:
            log.exception("tool %s failed", name)
            out = f"error: {type(e).__name__}: {e}"
        self._json(200, {"text": out, "is_error": out.startswith("error")})

    # -------------------------------------------------------------------------------------- refusals
    def _refuse(self, m: Meter, provider: str) -> bool:
        with m.lock:
            if m.blocked is None and m.exhausted():
                m.block("budget")
            why = m.blocked
        if why is None:
            return False
        msg = ("AutoPipe: this agent's budget is used up; it is paused until the user raises it." if why == "budget"
               else "AutoPipe: the ChatGPT plan's usage limit is reached; it is paused until the limit resets.")
        if provider == "claude":
            self._json(400, {"type": "error", "error": {"type": "invalid_request_error", "message": msg}})
        else:
            self._json(400, {"error": {"type": "invalid_request_error", "code": f"autopipe_{why}", "message": msg}})
        return True

    # -------------------------------------------------------------------------------------- Anthropic
    def _anthropic_kwargs(self, body: dict[str, Any]) -> dict[str, Any]:
        client = self.proxy.anthropic()
        allowed = set(inspect.signature(client.messages.create).parameters) - {"extra_headers", "extra_query",
                                                                                "extra_body", "timeout"}
        kw = {k: v for k, v in body.items() if k in allowed and k != "stream"}
        extra = {k: v for k, v in body.items() if k not in allowed and k != "stream"}
        if extra:
            kw["extra_body"] = extra
        beta = self.headers.get("anthropic-beta")
        if beta:
            kw["extra_headers"] = {"anthropic-beta": beta}
        return kw

    def _anthropic_error(self, e: Exception) -> None:
        resp = getattr(e, "response", None)
        status = getattr(e, "status_code", None) or 502
        try:
            body = resp.json() if resp is not None else None
        except Exception:
            body = None
        self._json(int(status), body or {"type": "error", "error": {"type": "api_error", "message": str(e)[:500]}})

    def _anthropic_messages(self, m: Meter, body: dict[str, Any]) -> None:
        if self._refuse(m, "claude"):
            return
        import anthropic

        client = self.proxy.anthropic()
        model = str(body.get("model", ""))
        kw = self._anthropic_kwargs(body)
        if not body.get("stream"):
            try:
                raw = client.messages.with_raw_response.create(**kw)
            except anthropic.APIStatusError as e:
                self._anthropic_error(e)
                return
            data = raw.http_response.content
            with contextlib.suppress(ValueError):
                self._account_claude(m, model, json.loads(data).get("usage") or {})
            self.send_response(raw.http_response.status_code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        usage: dict[str, Any] = {}
        try:
            with client.messages.with_streaming_response.create(**kw, stream=True) as r:
                self.send_response(r.http_response.status_code)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for line, ev in _sse_events(r.http_response.iter_bytes()):
                    if ev and ev.get("type") == "message_start":
                        usage.update((ev.get("message") or {}).get("usage") or {})
                    elif ev and ev.get("type") == "message_delta":
                        usage.update({k: v for k, v in (ev.get("usage") or {}).items() if v is not None})
                    self.wfile.write(line)
                    if line.strip() == b"":
                        self.wfile.flush()
        except anthropic.APIStatusError as e:
            self._anthropic_error(e)
            return
        finally:
            if usage:
                self._account_claude(m, model, usage)

    def _account_claude(self, m: Meter, model: str, usage: dict[str, Any]) -> None:
        with m.lock:
            m.model_calls += 1
            m.cost_usd += claude_cost(model, usage)
            m.input_tokens += int(usage.get("input_tokens") or 0)
            m.output_tokens += int(usage.get("output_tokens") or 0)
            over = m.exhausted()
        if over:
            m.block("budget")

    def _anthropic_count(self, body: dict[str, Any]) -> None:
        import anthropic

        client = self.proxy.anthropic()
        kw = {k: v for k, v in body.items() if k in ("messages", "model", "system", "tools", "tool_choice",
                                                     "thinking")}
        try:
            r = client.messages.count_tokens(**kw)
        except anthropic.APIStatusError as e:
            self._anthropic_error(e)
            return
        self._json(200, {"input_tokens": r.input_tokens})

    def _anthropic_models(self) -> None:
        import anthropic

        try:
            page = self.proxy.anthropic().models.list(limit=100)
            data = [{"id": x.id, "type": "model", "display_name": getattr(x, "display_name", x.id),
                     "created_at": str(getattr(x, "created_at", ""))} for x in page.data]
        except anthropic.APIStatusError as e:
            self._anthropic_error(e)
            return
        self._json(200, {"data": data, "has_more": False, "first_id": None, "last_id": None})

    # -------------------------------------------------------------------------------------- ChatGPT
    def _openai(self) -> httpx.Client:
        return httpx.Client(transport=self.proxy.openai_transport, timeout=httpx.Timeout(900.0, connect=30.0))

    def _token(self) -> str | None:
        from autopipe.chatgpt_auth import ChatGPTAuthError

        try:
            return str(self.proxy.chatgpt_auth().access_token())
        except ChatGPTAuthError as e:
            self._json(401, {"error": {"type": "invalid_request_error", "code": "autopipe_sign_in_required",
                                       "message": str(e)}})
            return None

    def _chatgpt_models(self) -> None:
        tok = self._token()
        if tok is None:
            return
        with self._openai() as h:
            r = h.get(f"{self.proxy.openai_base}/models", headers={"Authorization": f"Bearer {tok}"})
        if r.status_code != 200:
            self._json(r.status_code, _safe_json(r.content))
            return
        body = r.json()
        rows = (body.get("data") or body.get("models") or []) if isinstance(body, dict) else body
        data = [{"id": str(x.get("slug") or x.get("id")), "object": "model", "owned_by": "openai"} for x in rows
                if isinstance(x, dict) and x.get("visibility", "list") == "list" and (x.get("slug") or x.get("id"))]
        self._json(200, {"object": "list", "data": data})

    def _chatgpt_responses(self, m: Meter, body: dict[str, Any]) -> None:
        if self._refuse(m, "chatgpt"):
            return
        tok = self._token()
        if tok is None:
            return
        with m.lock:
            m.model_calls += 1  # a plan call counts when it is sent
        shaped = shape_chatgpt_request(body)
        hdrs = {"Authorization": f"Bearer {tok}", "Accept": "text/event-stream"}
        with self._openai() as h, h.stream("POST", f"{self.proxy.openai_base}/responses", json=shaped,
                                           headers=hdrs) as r:
            if r.status_code != 200:
                raw = r.read()
                err = _safe_json(raw)
                code = str(((err.get("error") or {}) if isinstance(err.get("error"), dict) else {}).get("code", ""))
                if code in USAGE_LIMIT_CODES:
                    m.block("plan_limit")
                self._json(r.status_code, err)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for line, ev in _sse_events(r.iter_bytes()):
                if ev:
                    typ = ev.get("type")
                    if typ == "response.completed":
                        u = (ev.get("response") or {}).get("usage") or {}
                        with m.lock:
                            m.input_tokens += int(u.get("input_tokens") or 0)
                            m.output_tokens += int(u.get("output_tokens") or 0)
                    elif typ in ("error", "response.failed"):
                        e = ev.get("error") or (ev.get("response") or {}).get("error") or {}
                        if str(e.get("code", "")) in USAGE_LIMIT_CODES:
                            m.block("plan_limit")
                self.wfile.write(line)
                if line.strip() == b"":
                    self.wfile.flush()
        if m.exhausted():
            m.block("budget")


def _safe_json(raw: bytes) -> dict[str, Any]:
    try:
        v = json.loads(raw or b"{}")
        return v if isinstance(v, dict) else {"error": {"message": str(v)[:500]}}
    except ValueError:
        return {"error": {"message": raw[:500].decode(errors="replace")}}
