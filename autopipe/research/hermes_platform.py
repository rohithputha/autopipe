"""Agent sessions on Hermes Agent, a local open-source harness, for Claude or the ChatGPT plan (decision 0018).

Each session gets its own Hermes profile under one AutoPipe-managed Hermes root (profiles share the root's
installed packages; `autopipe hermes-setup` prepares it) and its own `hermes gateway` process, driven through
Hermes's API server (`/v1/runs`, its event stream, `/steer`, `/stop`).

The model calls go to AutoPipe's local model proxy (model_proxy.py), never straight to a provider: the profile only
holds a per-session proxy key. AutoPipe's own tools (submit_candidate, ask_human, finish) reach Hermes through a
small MCP server (mcp_shim.py) whose calls come back to the supervisor through the proxy.

Configuration (environment):
  AUTOPIPE_HERMES_BIN       the `hermes` executable (default: `hermes` on PATH)
  AUTOPIPE_HERMES_HOME      the Hermes root AutoPipe uses (default: $AUTOPIPE_HOME/hermes). Never your own
                            ~/.hermes: agents would read and write its memory.
  AUTOPIPE_HERMES_SANDBOX   docker (default when a docker daemon is reachable) or local (commands run directly on
                            this machine, not isolated: must be set explicitly)
  AUTOPIPE_HERMES_IMAGE     docker image for the sandbox (default: Hermes's own)
  AUTOPIPE_CHATGPT_MODEL    model for ChatGPT sessions (default: the first one the plan lists)
  AUTOPIPE_CHATGPT_MAX_CALLS  model-call cap per ChatGPT session (default 150; a budget raise grants another block)
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import os
import queue
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import yaml

from autopipe.research import mcp_shim
from autopipe.research.model_proxy import Meter, ModelProxy
from autopipe.research.platform import AgentDefinition, AgentEvent, SessionHandle

log = logging.getLogger(__name__)

SETUP_COMMAND = "autopipe hermes-setup"


def hermes_bin() -> str | None:
    b = os.environ.get("AUTOPIPE_HERMES_BIN") or shutil.which("hermes")
    return b if b and Path(b).exists() else None


def hermes_root() -> Path:
    if os.environ.get("AUTOPIPE_HERMES_HOME"):
        return Path(os.environ["AUTOPIPE_HERMES_HOME"])
    from autopipe.registry import autopipe_home

    return autopipe_home() / "hermes"


def hermes_status() -> dict[str, Any]:
    """Whether the Hermes harness is usable here. No secrets."""
    b = hermes_bin()
    root = hermes_root()
    ready = bool(b) and (root / "installs").is_dir()
    out: dict[str, Any] = {"available": ready, "bin": b or "", "home": str(root)}
    if not b:
        out["how"] = ("Install Hermes Agent (github.com/NousResearch/hermes-agent) and put `hermes` on PATH or set "
                      f"AUTOPIPE_HERMES_BIN, then run `{SETUP_COMMAND}`.")
    elif not ready:
        out["how"] = f"Run `{SETUP_COMMAND}` once to prepare AutoPipe's Hermes home ({root})."
    return out


def setup(bin_path: str | None = None, extra_args: list[str] | None = None) -> int:
    """Prepare AutoPipe's Hermes root: install the packages Hermes needs (MCP support etc.) once, shared by every
    agent profile. Leaves the user's own ~/.hermes alone."""
    b = bin_path or hermes_bin()
    if not b:
        print(hermes_status()["how"], file=sys.stderr)
        return 2
    root = hermes_root()
    root.mkdir(parents=True, exist_ok=True)
    _write_yaml(root / "config.yaml", {"telemetry": {"shared_metrics": {"enabled": False, "send": False}},
                                       "auth": {"adopt_external_logins": False}})
    env = {**_base_env(root), "HERMES_HOME": str(root)}
    print(f"Preparing Hermes for AutoPipe in {root} (one-time download)...", file=sys.stderr)
    rc = subprocess.call([b, "pm", "install", "--without", "chromium", "--without", "cua-driver",
                          *(extra_args or [])], env=env)
    if rc:
        return rc
    # Hermes installs its Anthropic transport lazily on first use, which races when several agents start at once
    return subprocess.call([b, "pm", "install", "--extra", "anthropic"], env=env)


def _base_env(home: Path) -> dict[str, str]:
    """A scrubbed environment: no provider keys or tokens reach Hermes or the commands it runs."""
    keep = ("PATH", "LANG", "LC_ALL", "TZ", "TMPDIR", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "HTTPS_PROXY",
            "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy", "DOCKER_HOST")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.setdefault("PATH", "/usr/local/bin:/usr/bin:/bin")
    env["HOME"] = str(home / "home")
    (home / "home").mkdir(parents=True, exist_ok=True)
    env["TERM"] = "dumb"
    return env


def _write_yaml(p: Path, data: dict[str, Any]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=False))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _docker_ok() -> bool:
    from autopipe.research.chatgpt_platform import _docker_ok as ok

    return ok()


@dataclass
class _Session:
    id: str
    definition: AgentDefinition
    workspace: Path
    outputs: Path
    profile: Path
    port: int
    api_key: str
    proxy_key: str
    meter: Meter
    model: str
    proc: subprocess.Popen[bytes] | None = None
    run_id: str | None = None
    out: queue.Queue[AgentEvent] = field(default_factory=queue.Queue)
    results: dict[str, queue.Queue[str]] = field(default_factory=dict)
    pending_inputs: list[str] = field(default_factory=list)
    lock: threading.RLock = field(default_factory=threading.RLock)
    interrupted: bool = False
    closed: bool = False
    n: int = 0

    @property
    def base(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def eid(self) -> str:
        self.n += 1
        return f"{self.id}_e{self.n}"


class HermesPlatform:
    """AgentPlatform on Hermes Agent. `provider` is `claude` or `chatgpt`."""

    def __init__(self, provider: str = "claude", *, proxy: ModelProxy | None = None, bin_path: str | None = None,
                 root: Path | None = None, sandbox: str | None = None, start_timeout_s: float = 240.0):
        if provider not in ("claude", "chatgpt"):
            raise ValueError(f"unknown provider {provider!r}")
        self.provider = provider
        self.name = f"hermes-{provider}"
        self.bin = bin_path or hermes_bin()
        self.root = root or hermes_root()
        self.proxy = proxy or _shared_proxy()
        self.sandbox = (sandbox or os.environ.get("AUTOPIPE_HERMES_SANDBOX", "")).strip().lower()
        self.start_timeout_s = start_timeout_s
        self.sessions: dict[str, _Session] = {}

    # ------------------------------------------------------------------------------------------ setup
    def check(self) -> None:
        if not self.bin:
            raise RuntimeError(f"the Hermes harness is not set up: {hermes_status()['how']}")
        if not (self.root / "installs").is_dir():
            raise RuntimeError(f"the Hermes harness is not set up: run `{SETUP_COMMAND}` once to prepare "
                               f"AutoPipe's Hermes home ({self.root})")
        self._backend()  # a docker daemon, or an explicit AUTOPIPE_HERMES_SANDBOX=local
        if self.provider == "claude":
            from autopipe import auth

            if not auth.has_credentials():
                raise RuntimeError("Hermes on Claude needs Claude credentials: run `autopipe login` (or set "
                                   "ANTHROPIC_API_KEY)")
        else:
            from autopipe.chatgpt_auth import SIGN_IN_COMMAND

            if not self.proxy.chatgpt_auth().signed_in():
                raise RuntimeError(f"Hermes on ChatGPT needs a ChatGPT sign-in: run `{SIGN_IN_COMMAND}`")

    def _backend(self) -> str:
        if self.sandbox == "local":
            return "local"
        if self.sandbox in ("", "docker"):
            if _docker_ok():
                return "docker"
            raise RuntimeError("Hermes agents run their commands in a docker container, and no docker daemon is "
                               "reachable. Start docker, or set AUTOPIPE_HERMES_SANDBOX=local to run them directly "
                               "on this machine (not isolated).")
        raise RuntimeError(f"unknown AUTOPIPE_HERMES_SANDBOX={self.sandbox!r} (docker or local)")

    def _model(self, d: AgentDefinition) -> str:
        if self.provider == "claude":
            return d.model
        if os.environ.get("AUTOPIPE_CHATGPT_MODEL"):
            return os.environ["AUTOPIPE_CHATGPT_MODEL"]
        from autopipe.research.chatgpt_platform import ResponsesClient

        models = ResponsesClient(self.proxy.chatgpt_auth()).models()
        if not models:
            raise RuntimeError("your ChatGPT plan lists no models for apps; set AUTOPIPE_CHATGPT_MODEL")
        return models[0]

    def _config(self, s: _Session, backend: str) -> dict[str, Any]:
        proxy = self.proxy.url
        prov: dict[str, Any]
        if self.provider == "claude":
            prov = {"api": f"{proxy}/anthropic", "api_key": s.proxy_key, "transport": "anthropic_messages",
                    "default_model": s.model}
        else:
            prov = {"api": f"{proxy}/chatgpt/v1", "api_key": s.proxy_key, "transport": "codex_responses",
                    "default_model": s.model, "discover_models": False,
                    "context_length": int(os.environ.get("AUTOPIPE_CHATGPT_CONTEXT") or 200_000)}
        from autopipe._frozen import FROZEN, module_cmd

        shim = module_cmd("autopipe.research.mcp_shim") if FROZEN else [sys.executable, "-I", mcp_shim.__file__]
        ws = str(s.workspace)
        terminal: dict[str, Any] = {"backend": backend, "cwd": ws}
        if backend == "docker":
            terminal.update(docker_volumes=[f"{ws}:{ws}"], docker_mount_cwd_to_workspace=False,
                            container_persistent=False)
            if os.environ.get("AUTOPIPE_HERMES_IMAGE"):
                terminal["docker_image"] = os.environ["AUTOPIPE_HERMES_IMAGE"]
        return {
            "model": {"provider": "autopipe", "default": s.model},
            "providers": {"autopipe": prov},
            "agent": {"reasoning_effort": s.definition.effort, "max_turns": 400},
            "terminal": terminal,
            "mcp_servers": {"autopipe": {
                "command": shim[0], "args": shim[1:],
                "env": {"AUTOPIPE_TOOLS_URL": proxy, "AUTOPIPE_TOOLS_KEY": s.proxy_key},
                "timeout": 21600, "connect_timeout": 60}},
            "tools": {"tool_search": {"enabled": "off"}},
            "auth": {"adopt_external_logins": False},
            "telemetry": {"shared_metrics": {"enabled": False, "send": False}},
        }

    # ------------------------------------------------------------------------------------------ protocol
    def create_session(self, definition: AgentDefinition, *, title: str, message: Callable[[SessionHandle], str],
                       budget_usd: float, inputs: dict[str, Path], metadata: dict[str, str],
                       local_workspace: Path) -> SessionHandle:
        self.check()
        backend = self._backend()
        self.proxy.start()
        ws = local_workspace.resolve()
        data, outputs = ws / "data", ws / "outputs"
        for rel, src in inputs.items():
            dst = data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        outputs.mkdir(parents=True, exist_ok=True)
        sid = "sesn_hermes_" + hashlib.sha256(f"{title}{time.time_ns()}".encode()).hexdigest()[:12]
        handle = SessionHandle(sid, str(data), str(outputs), str(ws), trace_url=None, submit="path")

        calls = int(os.environ.get("AUTOPIPE_CHATGPT_MAX_CALLS") or 150)
        meter = Meter(self.provider, budget_usd=budget_usd if self.provider == "claude" else None,
                      max_calls=calls if self.provider == "chatgpt" else None,
                      tools=[{"name": t["name"], "description": t.get("description", ""),
                              "inputSchema": t.get("input_schema") or {"type": "object", "properties": {}}}
                             for t in definition.custom_tools])
        key = self.proxy.register(meter)
        s = _Session(sid, definition, ws, outputs, self.root / "profiles" / f"ap-{sid[-12:]}", _free_port(),
                     secrets.token_hex(24), key, meter, self._model(definition))
        meter.on_tool = lambda name, args: self._on_tool(s, name, args)
        meter.on_block = lambda why: self._on_block(s, why)
        self.sessions[sid] = s
        try:
            _write_yaml(s.profile / "config.yaml", self._config(s, backend))
            (s.profile / ".env").write_text(f"API_SERVER_ENABLED=true\nAPI_SERVER_KEY={s.api_key}\n"
                                            f"API_SERVER_PORT={s.port}\nAPI_SERVER_HOST=127.0.0.1\n")
            os.chmod(s.profile / ".env", 0o600)
            self._start_gateway(s)
            self._start_run(s, message(handle))
        except BaseException:
            self.close(sid)
            raise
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
        pass  # Hermes approvals are not used: AutoPipe runs agents in a sandbox with approvals off

    def send_message(self, session_id: str, text: str) -> None:
        s = self.sessions[session_id]
        with s.lock:
            if s.run_id is not None:
                try:
                    r = self._http(s).post(f"/v1/runs/{s.run_id}/steer", json={"text": text})
                    if r.status_code == 200 and r.json().get("accepted"):
                        return
                except httpx.HTTPError:
                    pass
                s.pending_inputs.append(text)  # the run is ending: becomes the next run's input
                return
            self._start_run(s, text)

    def interrupt(self, session_id: str) -> None:
        s = self.sessions[session_id]
        with s.lock:
            s.interrupted = True
            self._stop_run(s)

    def set_budget(self, session_id: str, usd: float) -> None:
        s = self.sessions[session_id]
        with s.meter.lock:
            if self.provider == "claude":
                if usd <= s.meter.cost_usd:
                    raise ValueError("new budget must exceed the consumed cost")
                s.meter.budget_usd = usd
            else:  # plan usage has no price: a raise grants another block of model calls
                s.meter.max_calls = s.meter.model_calls + int(os.environ.get("AUTOPIPE_CHATGPT_MAX_CALLS") or 150)
        s.meter.unblock()

    def cost_usd(self, session_id: str) -> float:
        s = self.sessions[session_id]
        return round(s.meter.cost_usd, 6) if self.provider == "claude" else 0.0

    def calls(self, session_id: str) -> tuple[int, int]:
        m = self.sessions[session_id].meter
        return m.model_calls, int(m.max_calls or 0)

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
        if s is None or s.closed:
            return
        s.closed = True
        with contextlib.suppress(Exception):
            self._stop_run(s)
        self.proxy.unregister(s.proxy_key)
        p = s.proc
        if p is not None and p.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGTERM)
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                pass
        if p is not None:
            with contextlib.suppress(OSError):  # anything of the gateway's still in its group (workers, tickers)
                os.killpg(p.pid, signal.SIGKILL)
            with contextlib.suppress(subprocess.TimeoutExpired):
                p.wait(timeout=10)
        for q in list(s.results.values()):
            q.put("error: session closed")
        # a profile is ~12 MB of Hermes state per agent: keep its log with the workspace, drop the rest
        with contextlib.suppress(OSError):
            shutil.copy2(s.profile / "autopipe-gateway.log", s.workspace / "hermes-gateway.log")
        if not os.environ.get("AUTOPIPE_HERMES_KEEP_PROFILES"):
            shutil.rmtree(s.profile, ignore_errors=True)

    # ------------------------------------------------------------------------------------------ gateway
    def _http(self, s: _Session, timeout: float = 30.0) -> httpx.Client:
        return httpx.Client(base_url=s.base, headers={"Authorization": f"Bearer {s.api_key}"}, timeout=timeout)

    def _start_gateway(self, s: _Session) -> None:
        assert self.bin
        env = {**_base_env(s.profile), "HERMES_HOME": str(s.profile)}
        logf = open(s.profile / "autopipe-gateway.log", "ab")  # noqa: SIM115 - lives as long as the process
        # `--force`: Hermes otherwise wants one host gateway multiplexing every profile; AutoPipe deliberately runs one
        # short-lived gateway per agent session. `--external-supervisor`: AutoPipe owns the process, so Hermes must
        # not respawn a detached replacement of itself.
        s.proc = subprocess.Popen([self.bin, "gateway", "run", "--force", "--external-supervisor"], cwd=s.profile, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, start_new_session=True)
        _live.add(s.proc)
        deadline = time.time() + self.start_timeout_s
        while time.time() < deadline:
            if s.proc.poll() is not None:
                raise RuntimeError(f"hermes gateway exited ({s.proc.returncode}); see {s.profile}/autopipe-gateway.log")
            try:
                if httpx.get(f"{s.base}/health", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
        raise RuntimeError(f"hermes gateway did not start within {self.start_timeout_s:.0f} s; see "
                           f"{s.profile}/autopipe-gateway.log")

    def _start_run(self, s: _Session, text: str) -> None:
        with s.lock:
            s.interrupted = False
            r = self._http(s).post("/v1/runs", json={"input": text, "instructions": s.definition.system,
                                                     "session_id": s.id})
            if r.status_code not in (200, 202):
                raise RuntimeError(f"hermes refused the run: HTTP {r.status_code} {r.text[:300]}")
            s.run_id = str(r.json()["run_id"])
            run_id = s.run_id
        threading.Thread(target=self._follow, args=(s, run_id), name=f"hermes-{s.id}", daemon=True).start()

    def _stop_run(self, s: _Session) -> None:
        if s.run_id is not None:
            with contextlib.suppress(httpx.HTTPError):
                self._http(s).post(f"/v1/runs/{s.run_id}/stop")

    # ------------------------------------------------------------------------------------------ events
    def _emit(self, s: _Session, typ: str, **kw: Any) -> None:
        s.out.put(AgentEvent(s.eid(), typ, **kw))

    def _usage(self, s: _Session) -> None:
        m = s.meter
        if self.provider == "claude":
            self._emit(s, "usage", cost_usd=round(m.cost_usd, 6))
        else:
            self._emit(s, "usage", cost_usd=0.0, input={"model_calls": m.model_calls, "max_calls": m.max_calls})

    def _follow(self, s: _Session, run_id: str) -> None:
        """Turn one Hermes run's event stream into AgentEvents; at its end, go idle or start the next run."""
        terminal: dict[str, Any] | None = None
        try:
            with self._http(s, timeout=None) as h, h.stream("GET", f"/v1/runs/{run_id}/events") as r:  # type: ignore[arg-type]
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    try:
                        ev = json.loads(line[5:].strip())
                    except ValueError:
                        continue
                    if self._map(s, ev):
                        terminal = ev
                        break
        except httpx.HTTPError as e:
            log.warning("hermes event stream for %s broke: %s", s.id, e)
        if terminal is None:  # stream ended early: ask for the run's final state
            terminal = self._wait_terminal(s, run_id)
        self._finish_run(s, run_id, terminal)

    def _map(self, s: _Session, ev: dict[str, Any]) -> bool:
        typ = str(ev.get("event", ""))
        if typ == "tool.started":
            self._emit(s, "tool_use", name=str(ev.get("tool", "")), input={"preview": ev.get("preview", "")})
        elif typ == "tool.completed":
            self._emit(s, "tool_result", name=str(ev.get("tool", "")), text=str(ev.get("preview", ""))[:4000])
        elif typ == "message.interim" and str(ev.get("text", "")).strip():
            self._emit(s, "message", text=str(ev["text"]))
        elif typ.startswith("subagent."):
            self._emit(s, "other", text=json.dumps(ev)[:2000], raw_type=typ)
        elif typ in ("run.completed", "run.failed", "run.cancelled", "run.interrupted"):
            return True
        return False

    def _wait_terminal(self, s: _Session, run_id: str) -> dict[str, Any]:
        for _ in range(600):
            try:
                st = self._http(s).get(f"/v1/runs/{run_id}").json()
            except (httpx.HTTPError, ValueError):
                st = {}
            status = str(st.get("status", ""))
            if status in ("completed", "failed", "cancelled", "interrupted"):
                return {"event": f"run.{status}", "output": st.get("output", ""), "error": st.get("error", "")}
            if s.closed or (s.proc is not None and s.proc.poll() is not None):
                return {"event": "run.failed", "error": "the hermes gateway stopped"}
            time.sleep(1)
        return {"event": "run.failed", "error": "lost track of the hermes run"}

    def _finish_run(self, s: _Session, run_id: str, ev: dict[str, Any]) -> None:
        typ = str(ev.get("event", ""))
        out = str(ev.get("output") or "").strip()
        if out and typ == "run.completed":
            self._emit(s, "message", text=out)
        if typ == "run.failed" and not s.meter.blocked:
            self._emit(s, "error", text=str(ev.get("error") or "the run failed")[:2000])
        with s.lock:
            if s.run_id == run_id:
                s.run_id = None
            nxt = "\n\n".join(s.pending_inputs) if s.pending_inputs and not s.meter.blocked and not s.closed else ""
            s.pending_inputs.clear()
            if nxt:
                self._start_run(s, nxt)  # a message arrived while the run was ending: keep going
                return
        self._usage(s)
        if s.meter.blocked:
            why = s.meter.blocked
            text = (f"This session used its {s.meter.max_calls} model calls." if why == "budget" and
                    self.provider == "chatgpt" else
                    "Your ChatGPT plan's usage limit for AutoPipe is reached; it resets on OpenAI's schedule "
                    "(chatgpt.com/settings/usage). Continue once it has." if why == "plan_limit" else "")
            self._emit(s, "idle", stop_reason="budget_reached", text=text)
        elif typ == "run.failed":
            self._emit(s, "idle", stop_reason="retries_exhausted")
        else:
            self._emit(s, "idle", stop_reason="end_turn",
                       text="interrupted" if typ in ("run.cancelled", "run.interrupted") else "")

    # ------------------------------------------------------------------------------------------ hooks
    def _on_tool(self, s: _Session, name: str, args: dict[str, Any]) -> str:
        cid = "call_" + uuid.uuid4().hex[:16]
        q: queue.Queue[str] = queue.Queue()
        s.results[cid] = q
        s.out.put(AgentEvent(cid, "custom_tool_use", name=name, input=args))
        try:
            while True:
                try:
                    return q.get(timeout=0.5)
                except queue.Empty:
                    if s.closed:
                        return "error: session closed"
        finally:
            s.results.pop(cid, None)

    def _on_block(self, s: _Session, why: str) -> None:
        threading.Thread(target=self._stop_run, args=(s,), daemon=True).start()


_live: set[subprocess.Popen[bytes]] = set()
_proxy: ModelProxy | None = None
_proxy_lock = threading.Lock()


def _shared_proxy() -> ModelProxy:
    global _proxy
    with _proxy_lock:
        if _proxy is None:
            _proxy = ModelProxy()
        return _proxy


def _cleanup() -> None:
    for p in list(_live):
        if p.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(p.pid, signal.SIGTERM)


import atexit  # noqa: E402

atexit.register(_cleanup)
