"""Agent sessions that run on the user's ChatGPT plan (decision 0017).

OpenAI hosts no agent loop for plan sharing, so this module is the loop: a thread per session calls the Responses
API with the signed-in user's token (see autopipe/chatgpt_auth.py), runs the model's tool calls on this machine,
and turns everything into the same `AgentEvent`s the supervisors already consume.

Tools given to the model:
  bash, read_file, write_file, edit_file, list_dir  run here, confined to the session workspace
  web_search                                        OpenAI-hosted (dropped automatically if not allowed)
  the definition's custom tools                     answered by the supervisor (submit_candidate, ask_human, ...)

Where `bash` runs (AUTOPIPE_CHATGPT_SANDBOX):
  docker  a long-lived container per session (image AUTOPIPE_CHATGPT_IMAGE, default python:3.12) with the workspace
          mounted at the same path. The default when a docker daemon is reachable.
  local   a subprocess on this machine, in the workspace, with a scrubbed environment. Not a sandbox: it can
          read anything your user can. Only used when you set it explicitly.

Budgets: plan usage has no dollar price, so sessions report $0 and are capped in model calls instead
(AUTOPIPE_CHATGPT_MAX_CALLS, default 150 per session; raising the budget in the UI grants another block). Hitting
the plan's own usage limit (or the per-app limit the user set in ChatGPT) pauses the session the same way.
"""

from __future__ import annotations

import atexit
import contextlib
import hashlib
import json
import logging
import os
import queue
import shutil
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from autopipe.chatgpt_auth import USAGE_URL, ChatGPTAuth, ChatGPTAuthError, SignInRequired, default_auth
from autopipe.research.platform import AgentDefinition, AgentEvent, SessionHandle

log = logging.getLogger(__name__)

API_BASE = "https://api.openai.com/v1"
MAX_TOOL_OUTPUT = 20_000
MAX_HISTORY_CHARS = 600_000
TOOL_NOTE = """

# Your environment
You run as an AutoPipe agent through the user's ChatGPT plan. Your tools:
- `bash` runs a shell command in your working directory and returns its output (long output is truncated).
- `read_file`, `write_file`, `edit_file`, `list_dir` work on files in your working directory.
- `web_search` (when available) searches the web.
Paths may be relative to the working directory or absolute inside it. Work step by step and check results."""

BUILTIN_TOOLS: list[dict[str, Any]] = [
    {"type": "function", "name": "bash", "description": "Run a bash command in the working directory.",
     "parameters": {"type": "object", "properties": {
         "command": {"type": "string"},
         "timeout_s": {"type": "integer", "description": "default 600, max 3600"}}, "required": ["command"]}},
    {"type": "function", "name": "read_file", "description": "Read a text file (optionally a line range).",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "offset": {"type": "integer", "description": "first line, 1-based"},
         "limit": {"type": "integer"}}, "required": ["path"]}},
    {"type": "function", "name": "write_file", "description": "Create or overwrite a file.",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                    "required": ["path", "content"]}},
    {"type": "function", "name": "edit_file",
     "description": "Replace one exact occurrence of `old` with `new` in a file.",
     "parameters": {"type": "object", "properties": {
         "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
         "required": ["path", "old", "new"]}},
    {"type": "function", "name": "list_dir", "description": "List a directory (2 levels).",
     "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": []}},
]
_BUILTIN_NAMES = {t["name"] for t in BUILTIN_TOOLS}


class ResponsesError(RuntimeError):
    def __init__(self, status: int, code: str, message: str, param: str | None = None):
        super().__init__(f"{code}: {message}" if message else code)
        self.status, self.code, self.message, self.param = status, code, message, param


def _truncate(s: str, n: int = MAX_TOOL_OUTPUT) -> str:
    if len(s) <= n:
        return s
    half = n // 2
    return f"{s[:half]}\n... [{len(s) - n} characters cut] ...\n{s[-half:]}"


# ================================================================================================ sandboxes
def _docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


class LocalShell:
    kind = "local"

    def __init__(self, workspace: Path):
        self.ws = workspace
        self.proc: subprocess.Popen[bytes] | None = None
        self.env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(workspace),
                    "LANG": os.environ.get("LANG", "C.UTF-8"), "PYTHONUNBUFFERED": "1", "TERM": "dumb"}

    def _argv(self, command: str) -> list[str]:
        return ["bash", "-lc", command]

    def run(self, command: str, timeout_s: float) -> str:
        self.proc = subprocess.Popen(self._argv(command), cwd=self.ws, env=self.env, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            out, _ = self.proc.communicate(timeout=timeout_s)
            code = self.proc.returncode
            text = out.decode(errors="replace")
        except subprocess.TimeoutExpired:
            self.kill()
            out, _ = self.proc.communicate()
            return _truncate(out.decode(errors="replace")) + f"\n[timed out after {timeout_s:.0f} s]"
        finally:
            self.proc = None
        return _truncate(text) + (f"\n[exit code {code}]" if code else "")

    def kill(self) -> None:
        p = self.proc
        if p and p.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGKILL)

    def close(self) -> None:
        self.kill()


class DockerShell(LocalShell):
    kind = "docker"
    _live: set[str] = set()

    def __init__(self, workspace: Path, image: str):
        super().__init__(workspace)
        self.name = "autopipe-" + hashlib.sha256(f"{workspace}{time.time_ns()}".encode()).hexdigest()[:12]
        ws = str(workspace.resolve())
        uid = f"{os.getuid()}:{os.getgid()}" if hasattr(os, "getuid") else None
        cmd = ["docker", "run", "-d", "--rm", "--name", self.name, "-v", f"{ws}:{ws}", "-w", ws,
               "-e", f"HOME={ws}", "-e", "PYTHONUNBUFFERED=1"] + (["--user", uid] if uid else []) + \
              [image, "sleep", "infinity"]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r.returncode != 0:
            raise RuntimeError(f"could not start the sandbox container ({image}): {r.stderr.strip()[:500]}")
        DockerShell._live.add(self.name)

    def _argv(self, command: str) -> list[str]:
        return ["docker", "exec", self.name, "bash", "-lc", command]

    def kill(self) -> None:
        super().kill()
        if self.proc is not None:  # the exec'd process keeps running in the container: restart its shell tree
            subprocess.run(["docker", "exec", self.name, "pkill", "-KILL", "-f", "bash -lc"], capture_output=True)

    def close(self) -> None:
        super().close()
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        DockerShell._live.discard(self.name)


@atexit.register
def _cleanup_containers() -> None:
    for n in list(DockerShell._live):
        with contextlib.suppress(Exception):
            subprocess.run(["docker", "rm", "-f", n], capture_output=True, timeout=30)


def make_shell(workspace: Path) -> LocalShell:
    mode = os.environ.get("AUTOPIPE_CHATGPT_SANDBOX", "").strip().lower()
    if mode == "local":
        return LocalShell(workspace)
    if mode in ("", "docker"):
        if _docker_ok():
            return DockerShell(workspace, os.environ.get("AUTOPIPE_CHATGPT_IMAGE", "python:3.12"))
        raise RuntimeError("ChatGPT agents run their commands in a docker container, and no docker daemon is "
                           "reachable. Start docker, or set AUTOPIPE_CHATGPT_SANDBOX=local to run them directly "
                           "on this machine (not isolated).")
    raise RuntimeError(f"unknown AUTOPIPE_CHATGPT_SANDBOX={mode!r} (use docker or local)")


# ================================================================================================ Responses API
class ResponsesClient:
    """Minimal streaming client for POST /v1/responses with a ChatGPT plan token."""

    def __init__(self, auth: ChatGPTAuth, base_url: str = API_BASE, transport: httpx.BaseTransport | None = None):
        self.auth, self.base = auth, base_url.rstrip("/")
        self.transport = transport

    def _client(self) -> httpx.Client:
        return httpx.Client(transport=self.transport, timeout=httpx.Timeout(600.0, connect=30.0))

    def models(self) -> list[str]:
        with self._client() as h:
            r = h.get(f"{self.base}/models", headers=self._headers())
        if r.status_code != 200:
            raise _api_error(r.status_code, r.content)
        body = r.json()
        rows = body.get("data") or body.get("models") or [] if isinstance(body, dict) else body
        return [str(m.get("slug") or m.get("id")) for m in rows
                if isinstance(m, dict) and m.get("visibility", "list") == "list" and (m.get("slug") or m.get("id"))]

    def _headers(self, retry_token: bool = False) -> dict[str, str]:
        tok = self.auth.refresh() if retry_token else self.auth.access_token()
        return {"Authorization": f"Bearer {tok}", "Accept": "text/event-stream"}

    def create(self, body: dict[str, Any], cancelled: Callable[[], bool]) -> dict[str, Any]:
        """Stream one response. Returns {"output": [items], "usage": {...}}; raises ResponsesError."""
        for attempt in (0, 1):
            try:
                return self._stream(body, cancelled, retry_token=attempt == 1)
            except ResponsesError as e:
                if e.status == 401 and attempt == 0:
                    continue  # token may have just expired: refresh once
                raise
        raise AssertionError("unreachable")

    def _stream(self, body: dict[str, Any], cancelled: Callable[[], bool], retry_token: bool) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        with self._client() as h, h.stream("POST", f"{self.base}/responses", json=body,
                                             headers=self._headers(retry_token)) as r:
            if r.status_code != 200:
                raise _api_error(r.status_code, r.read())
            event = ""
            for line in r.iter_lines():
                if cancelled():
                    raise _Cancelled()
                if line.startswith("event:"):
                    event = line[6:].strip()
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if not data or data == "[DONE]":
                    continue
                ev = json.loads(data)
                typ = ev.get("type") or event
                if typ == "response.output_item.done":
                    items.append(ev["item"])
                elif typ == "response.completed":
                    resp = ev.get("response") or {}
                    return {"output": items or list(resp.get("output") or []), "usage": resp.get("usage") or {}}
                elif typ in ("response.failed", "response.incomplete"):
                    resp = ev.get("response") or {}
                    err = resp.get("error") or {}
                    if typ == "response.incomplete":
                        why = (resp.get("incomplete_details") or {}).get("reason", "incomplete")
                        if items:  # keep what we got; the model continues next turn
                            return {"output": items, "usage": resp.get("usage") or {}, "incomplete": why}
                        raise ResponsesError(200, "incomplete", str(why))
                    raise ResponsesError(200, str(err.get("code") or "failed"), str(err.get("message") or ""))
                elif typ == "error":
                    err = ev.get("error") if isinstance(ev.get("error"), dict) else ev
                    raise ResponsesError(200, str(err.get("code") or "error"), str(err.get("message") or ""),
                                         err.get("param"))
        raise ResponsesError(0, "stream_ended", "the stream ended before the response completed")


class _Cancelled(Exception):
    pass


def _api_error(status: int, raw: bytes) -> ResponsesError:
    try:
        body = json.loads(raw or b"{}")
    except ValueError:
        return ResponsesError(status, f"http_{status}", raw[:300].decode(errors="replace"))
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return ResponsesError(status, str(err.get("code") or err.get("type") or f"http_{status}"),
                              str(err.get("message") or ""), err.get("param"))
    if isinstance(body, dict) and "detail" in body:
        return ResponsesError(status, f"http_{status}", str(body["detail"])[:500])
    return ResponsesError(status, f"http_{status}", "")


# ================================================================================================ sessions
@dataclass
class _Session:
    id: str
    definition: AgentDefinition
    workspace: Path
    outputs: Path
    shell: LocalShell
    max_calls: int
    history: list[dict[str, Any]] = field(default_factory=list)
    out: queue.Queue[AgentEvent] = field(default_factory=queue.Queue)
    inbox: queue.Queue[str] = field(default_factory=queue.Queue)
    results: dict[str, queue.Queue[str]] = field(default_factory=dict)
    calls: int = 0
    n: int = 0
    interrupted: threading.Event = field(default_factory=threading.Event)
    resume: threading.Event = field(default_factory=threading.Event)
    closed: bool = False
    drop: set[str] = field(default_factory=set)  # request features the service refused

    def eid(self) -> str:
        self.n += 1
        return f"{self.id}_e{self.n}"


class ChatGPTPlatform:
    """AgentPlatform on the user's ChatGPT plan. See the module docstring."""

    name = "chatgpt"
    IDLE_LIMIT_S = 6 * 3600  # a session nobody resumes for this long ends

    def __init__(self, auth: ChatGPTAuth | None = None, client: ResponsesClient | None = None,
                 shell_factory: Callable[[Path], LocalShell] | None = None, retry_base_s: float = 5.0):
        self.auth = auth or default_auth()
        self.client = client or ResponsesClient(self.auth)
        self.shell_factory = shell_factory or make_shell
        self.retry_base_s = retry_base_s
        self.sessions: dict[str, _Session] = {}
        self._model: str | None = os.environ.get("AUTOPIPE_CHATGPT_MODEL") or None

    def model(self) -> str:
        if not self._model:
            models = self.client.models()
            if not models:
                raise RuntimeError("your ChatGPT plan lists no models for apps; set AUTOPIPE_CHATGPT_MODEL")
            self._model = models[0]
        return self._model

    # -------------------------------------------------------------------------------------- protocol
    def create_session(self, definition: AgentDefinition, *, title: str, message: Callable[[SessionHandle], str],
                       budget_usd: float, inputs: dict[str, Path], metadata: dict[str, str],
                       local_workspace: Path) -> SessionHandle:
        if not self.auth.signed_in():
            raise SignInRequired()
        ws = local_workspace.resolve()
        data, outputs = ws / "data", ws / "outputs"
        for rel, src in inputs.items():
            dst = data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        outputs.mkdir(parents=True, exist_ok=True)
        sid = "sesn_chatgpt_" + hashlib.sha256(f"{title}{time.time_ns()}".encode()).hexdigest()[:12]
        handle = SessionHandle(sid, str(data), str(outputs), str(ws), trace_url=None, submit="path")
        max_calls = int(os.environ.get("AUTOPIPE_CHATGPT_MAX_CALLS") or 150)
        s = _Session(sid, definition, ws, outputs, self.shell_factory(ws), max_calls)
        s.history.append({"role": "user", "content": message(handle)})
        self.sessions[sid] = s
        threading.Thread(target=self._worker, args=(s,), name=f"chatgpt-{sid}", daemon=True).start()
        return handle

    def events(self, session_id: str) -> Iterator[AgentEvent]:
        s = self.sessions[session_id]
        while True:
            ev = s.out.get()
            yield ev
            if ev.type in ("idle", "terminated"):
                return

    def send_tool_result(self, session_id: str, tool_use_id: str, text: str) -> None:
        q = self.sessions[session_id].results.get(tool_use_id)
        if q is not None:
            q.put(text)

    def confirm_tool(self, session_id: str, tool_use_id: str, allow: bool) -> None:
        pass  # tools here never ask

    def send_message(self, session_id: str, text: str) -> None:
        s = self.sessions[session_id]
        s.inbox.put(text)
        s.resume.set()

    def interrupt(self, session_id: str) -> None:
        s = self.sessions[session_id]
        s.interrupted.set()
        s.shell.kill()

    def set_budget(self, session_id: str, usd: float) -> None:
        """Plan usage has no price: a raise grants another block of model calls (and retries a usage limit)."""
        s = self.sessions[session_id]
        s.max_calls = s.calls + int(os.environ.get("AUTOPIPE_CHATGPT_MAX_CALLS") or 150)
        s.resume.set()

    def cost_usd(self, session_id: str) -> float:
        return 0.0

    def calls(self, session_id: str) -> tuple[int, int]:
        s = self.sessions[session_id]
        return s.calls, s.max_calls

    def fetch_output(self, session_id: str, name: str, dest: Path) -> Path:
        s = self.sessions[session_id]
        src = (s.outputs / Path(name).name).resolve()
        if not src.is_relative_to(s.outputs) or not src.is_file():
            raise FileNotFoundError(f"{name} not found in outputs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest

    def close(self, session_id: str) -> None:
        s = self.sessions.get(session_id)
        if s and not s.closed:
            s.closed = True
            s.resume.set()
            s.shell.close()

    # -------------------------------------------------------------------------------------- the loop
    def _emit(self, s: _Session, typ: str, **kw: Any) -> None:
        s.out.put(AgentEvent(s.eid(), typ, **kw))

    def _usage(self, s: _Session) -> None:
        self._emit(s, "usage", cost_usd=0.0, input={"model_calls": s.calls, "max_calls": s.max_calls})

    def _idle(self, s: _Session, reason: str, text: str = "") -> bool:
        """Report idle, then wait to be resumed (a message, a budget raise). False when the session should end."""
        self._usage(s)
        s.resume.clear()
        self._emit(s, "idle", stop_reason=reason, text=text)
        if s.closed:
            return False
        if reason == "retries_exhausted":
            return False
        woke = s.resume.wait(self.IDLE_LIMIT_S)
        return woke and not s.closed

    def _drain_inbox(self, s: _Session) -> None:
        while True:
            try:
                msg = s.inbox.get_nowait()
            except queue.Empty:
                return
            s.history.append({"role": "user", "content": msg})

    def _worker(self, s: _Session) -> None:
        try:
            self._loop(s)
        except Exception as e:  # never leave the supervisor waiting
            log.exception("ChatGPT session %s crashed", s.id)
            self._emit(s, "error", text=f"{type(e).__name__}: {e}"[:2000])
            self._emit(s, "terminated")
        finally:
            s.shell.close()

    def _loop(self, s: _Session) -> None:
        failures = 0
        while not s.closed:
            self._drain_inbox(s)
            if s.interrupted.is_set():
                s.interrupted.clear()
                if not self._idle(s, "end_turn", "interrupted"):
                    break
                continue
            if s.calls >= s.max_calls:
                if not self._idle(s, "budget_reached", f"This session used its {s.max_calls} model calls."):
                    break
                continue
            try:
                resp = self.client.create(self._request(s), cancelled=s.interrupted.is_set)
                failures = 0
            except _Cancelled:
                continue
            except SignInRequired as e:
                self._emit(s, "error", text=str(e))
                self._idle(s, "retries_exhausted")
                break
            except ChatGPTAuthError as e:
                failures += 1
                if failures > 5:
                    self._emit(s, "error", text=str(e))
                    self._idle(s, "retries_exhausted")
                    break
                self._sleep(s, failures)
                continue
            except (ResponsesError, httpx.HTTPError) as e:
                act = self._on_error(s, e, failures)
                if act == "retry":
                    failures += 1
                    continue
                if act == "pause":
                    if not self._idle(s, "budget_reached",
                                      f"Your ChatGPT plan's usage limit for AutoPipe is reached. It resets on "
                                      f"OpenAI's schedule; see {USAGE_URL}. Continue once it has."):
                        break
                    continue
                self._emit(s, "error", text=str(e)[:2000])
                self._idle(s, "retries_exhausted")
                break
            s.calls += 1
            self._usage(s)
            calls = self._absorb(s, resp["output"])
            if not calls:
                if resp.get("incomplete"):
                    s.history.append({"role": "user", "content": "Continue."})
                    continue
                if not self._idle(s, "end_turn"):
                    break
                continue
            for c in calls:
                if s.interrupted.is_set():
                    out = "error: interrupted by the user before this tool ran"
                else:
                    out = self._run_tool(s, c)
                s.history.append({"type": "function_call_output", "call_id": c["call_id"], "output": out})
        s.closed = True

    def _sleep(self, s: _Session, n: int) -> None:
        s.interrupted.wait(min(120.0, self.retry_base_s * 2 ** (n - 1)))

    def _on_error(self, s: _Session, e: Exception, failures: int) -> str:
        if isinstance(e, httpx.HTTPError):
            if failures >= 5:
                return "fail"
            self._sleep(s, failures + 1)
            return "retry"
        assert isinstance(e, ResponsesError)
        code = e.code
        if code == "subscription_sharing_usage_limit_exceeded" or e.status == 429 and "usage_limit" in code:
            return "pause"
        if code == "subscription_sharing_unsupported_capability":
            what = (e.param or "").lower()
            for feat in ("web_search", "reasoning", "tools"):
                if feat in what and feat not in s.drop:
                    s.drop.add(feat)
                    self._emit(s, "other", text=f"ChatGPT plan usage does not allow `{feat}` here; continuing "
                                                f"without it.")
                    return "retry"
            return "fail"
        if code in ("subscription_sharing_invalid_user", "subscription_sharing_user_not_eligible",
                    "subscription_sharing_route_not_supported"):
            return "fail"
        if e.status in (0, 500, 502, 503, 504) or code in ("subscription_sharing_usage_unavailable",
                                                            "user_unavailable", "stream_ended", "server_error"):
            if failures >= 6:
                return "fail"
            self._sleep(s, failures + 1)
            return "retry"
        if e.status == 429:
            if failures >= 6:
                return "fail"
            self._sleep(s, failures + 1)
            return "retry"
        return "fail"

    def _request(self, s: _Session) -> dict[str, Any]:
        d = s.definition
        tools: list[dict[str, Any]] = list(BUILTIN_TOOLS)
        for t in d.custom_tools:
            tools.append({"type": "function", "name": t["name"], "description": t.get("description", ""),
                          "parameters": t.get("input_schema") or {"type": "object", "properties": {}}})
        if d.web and "web_search" not in s.drop:
            tools.append({"type": "web_search"})
        self._compact(s)
        body: dict[str, Any] = {"model": self.model(), "instructions": d.system + TOOL_NOTE, "input": s.history,
                                "tools": tools, "store": False, "stream": True}
        if d.effort and "reasoning" not in s.drop:
            body["reasoning"] = {"effort": d.effort}
        return body

    def _absorb(self, s: _Session, output: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Append the model's turn to the history (without ids or reasoning) and emit its events."""
        calls: list[dict[str, Any]] = []
        for it in output:
            typ = it.get("type")
            if typ == "message":
                text = "".join(c.get("text", "") for c in it.get("content") or []
                               if c.get("type") in ("output_text", "text"))
                if text:
                    s.history.append({"role": "assistant", "content": text})
                    self._emit(s, "message", text=text)
            elif typ == "function_call":
                call = {"type": "function_call", "call_id": it["call_id"], "name": it["name"],
                        "arguments": it.get("arguments") or "{}"}
                s.history.append(call)
                calls.append(call)
            elif typ == "web_search_call":
                q = ((it.get("action") or {}).get("query")) or ""
                self._emit(s, "tool_use", name="web_search", input={"query": q})
            # reasoning items are dropped: with store=false they cannot be referenced later
        return calls

    def _run_tool(self, s: _Session, call: dict[str, Any]) -> str:
        name = call["name"]
        try:
            args = json.loads(call["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
        except ValueError as e:
            return f"error: invalid JSON arguments: {e}"
        if name in _BUILTIN_NAMES:
            self._emit(s, "tool_use", name=name, input=args)
            try:
                out = self._builtin(s, name, args)
            except Exception as e:
                out = f"error: {type(e).__name__}: {e}"
            out = _truncate(out)
            self._emit(s, "tool_result", name=name, text=out[:4000])
            return out
        if name not in {t["name"] for t in s.definition.custom_tools}:
            return f"error: unknown tool {name}"
        q: queue.Queue[str] = queue.Queue()
        s.results[call["call_id"]] = q  # the event id is the call id: send_tool_result names it
        s.out.put(AgentEvent(call["call_id"], "custom_tool_use", name=name, input=args))
        try:
            while True:
                try:
                    return _truncate(q.get(timeout=0.5), 60_000)
                except queue.Empty:
                    if s.closed:
                        return "error: session closed"
        finally:
            s.results.pop(call["call_id"], None)

    # -------------------------------------------------------------------------------------- built-in tools
    def _path(self, s: _Session, p: str | None) -> Path:
        ws = s.workspace
        target = (ws / (p or ".")).resolve()
        if not target.is_relative_to(ws):
            raise PermissionError(f"{p} is outside the working directory {ws}")
        return target

    def _builtin(self, s: _Session, name: str, a: dict[str, Any]) -> str:
        if name == "bash":
            t = max(1, min(3600, int(a.get("timeout_s") or 600)))
            return s.shell.run(str(a["command"]), t) or "(no output)"
        if name == "read_file":
            p = self._path(s, a["path"])
            lines = p.read_text(errors="replace").splitlines()
            off = max(1, int(a.get("offset") or 1))
            lim = int(a.get("limit") or 2000)
            chunk = lines[off - 1: off - 1 + lim]
            return "\n".join(f"{i}\t{ln}" for i, ln in enumerate(chunk, off)) or "(empty)"
        if name == "write_file":
            p = self._path(s, a["path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(a["content"]))
            return f"wrote {p.relative_to(s.workspace)} ({len(str(a['content']))} chars)"
        if name == "edit_file":
            p = self._path(s, a["path"])
            text = p.read_text()
            n = text.count(str(a["old"]))
            if n != 1:
                return f"error: `old` occurs {n} times in {a['path']}; it must occur exactly once"
            p.write_text(text.replace(str(a["old"]), str(a["new"]), 1))
            return f"edited {p.relative_to(s.workspace)}"
        if name == "list_dir":
            root = self._path(s, a.get("path"))
            rows = []
            for c in sorted(root.iterdir()):
                rows.append(c.name + ("/" if c.is_dir() else ""))
                if c.is_dir() and c.name not in (".venv", "__pycache__", ".git"):
                    sub = sorted(c.iterdir())
                    rows += [f"  {g.name}{'/' if g.is_dir() else ''}" for g in sub[:50]]
                    if len(sub) > 50:
                        rows.append(f"  ... {len(sub) - 50} more")
            return "\n".join(rows[:1000]) or "(empty)"
        raise ValueError(name)

    # -------------------------------------------------------------------------------------- context
    @staticmethod
    def _size(items: list[dict[str, Any]]) -> int:
        return sum(len(json.dumps(i)) for i in items)

    def _compact(self, s: _Session) -> None:
        """Keep the request bounded: drop the oldest turns after the first message, never splitting a tool call
        from its output."""
        if self._size(s.history) <= MAX_HISTORY_CHARS:
            return
        first, rest = s.history[0], s.history[1:]
        while rest and self._size(rest) > MAX_HISTORY_CHARS * 0.6:
            rest.pop(0)
            while rest and rest[0].get("type") == "function_call_output":
                rest.pop(0)
        note = {"role": "user", "content": "[Older steps were removed to save space. Your files are unchanged; "
                                           "check NOTES.md and the working directory to recall progress.]"}
        s.history[:] = [first, note, *rest]
