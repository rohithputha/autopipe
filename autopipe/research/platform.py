"""Where agent sessions run.

`AgentPlatform` is the small interface the supervisors use. Two implementations:

* `ManagedAgentsPlatform` - Claude Managed Agents. The agent loop runs on Anthropic's orchestration layer
  (long-running, resumable, context compaction, hard per-session dollar budgets); tools run either in an
  Anthropic cloud container (`sandbox="cloud"`) or on our own hosts (`sandbox="self_hosted"`, e.g. a GPU box),
  where a worker in this process claims the session's work and executes tool calls in a per-session workspace.
* `ScriptedPlatform` - a deterministic stand-in used by tests and offline demos. Scripts are Python generators
  that write real candidate code and call the same custom tools, so everything downstream (scoring, budgets,
  human steering, export) is exercised for real.
"""

from __future__ import annotations

import hashlib
import json
import os
import queue
import shutil
import tarfile
import threading
import time
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from autopipe.registry import autopipe_home


@dataclass
class AgentEvent:
    """Normalised session event. `type` is one of: message, tool_use, tool_result, custom_tool_use, permission_ask,
    idle, terminated, error, usage, other."""

    id: str
    type: str
    text: str = ""
    name: str = ""
    input: dict[str, Any] = field(default_factory=dict)
    stop_reason: str | None = None
    cost_usd: float | None = None
    raw_type: str = ""


@dataclass
class AgentDefinition:
    kind: str  # researcher | engineer
    name: str
    system: str
    custom_tools: list[dict[str, Any]]
    web: bool = True
    model: str = "claude-opus-5-5"
    effort: str = "high"

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps([self.name, self.system, self.custom_tools, self.web, self.model,
                                          self.effort], sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class SessionHandle:
    id: str
    data_root: str  # where the agent finds its inputs
    outputs_root: str  # where the agent must write archives it submits
    workspace: str  # its working directory
    trace_url: str | None = None
    submit: str = "path"  # "path": submit a directory under the workspace; "archive": a .tar.gz in outputs_root


class AgentPlatform(Protocol):
    name: str

    def create_session(self, definition: AgentDefinition, *, title: str, message: Callable[[SessionHandle], str],
                       budget_usd: float, inputs: dict[str, Path], metadata: dict[str, str],
                       local_workspace: Path) -> SessionHandle: ...

    def events(self, session_id: str) -> Iterator[AgentEvent]: ...

    def send_tool_result(self, session_id: str, tool_use_id: str, text: str) -> None: ...

    def confirm_tool(self, session_id: str, tool_use_id: str, allow: bool) -> None: ...

    def send_message(self, session_id: str, text: str) -> None: ...

    def interrupt(self, session_id: str) -> None: ...

    def set_budget(self, session_id: str, usd: float) -> None: ...

    def cost_usd(self, session_id: str) -> float: ...

    def fetch_output(self, session_id: str, name: str, dest: Path) -> Path: ...


def safe_extract(archive: Path, dest: Path) -> Path:
    """Extract a .tar.gz submission, refusing absolute paths, `..` and links that escape `dest`."""
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    root = dest.resolve()
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            target = (root / m.name).resolve()
            if not target.is_relative_to(root) or m.isdev() or ((m.issym() or m.islnk()) and (
                    Path(m.linkname).is_absolute() or not (target.parent / m.linkname).resolve().is_relative_to(root))):
                raise ValueError(f"unsafe path in archive: {m.name}")
        tf.extractall(root, filter="data")
    return dest


# ================================================================================================ Managed Agents
def _toolset(web: bool) -> dict[str, Any]:
    return {
        "type": "agent_toolset_20260401",
        "default_config": {"enabled": True, "permission_policy": {"type": "auto"}},
        "configs": [{"name": "web_fetch", "enabled": web}, {"name": "web_search", "enabled": web}],
    }


RESEARCH_HOSTS = ["arxiv.org", "huggingface.co", "hf.co", "github.com", "githubusercontent.com", "pytorch.org",
                  "paperswithcode.com", "openreview.net", "thecvf.com", "aclanthology.org", "ultralytics.com",
                  "docs.ultralytics.com", "readthedocs.io", "pypi.org", "pythonhosted.org", "nvidia.com"]


class ManagedAgentsPlatform:
    """Claude Managed Agents (beta). Agent and environment objects are created once and their IDs persisted in
    $AUTOPIPE_HOME/managed_agents.json; a changed definition updates the agent in place (new version).

    Configuration (environment variables):
      credentials                      the SDK's own chain: `autopipe login` (browser sign-in profile, preferred),
                                       or ANTHROPIC_API_KEY (servers / CI); see autopipe/auth.py
      AUTOPIPE_MA_SANDBOX              cloud (default) | self_hosted
      AUTOPIPE_MA_ENVIRONMENT_ID       existing environment to use (required for self_hosted)
      ANTHROPIC_ENVIRONMENT_KEY        self_hosted only: the environment key generated in the Console
      AUTOPIPE_MA_NETWORK              cloud only: limited (default; package managers + RESEARCH_HOSTS) | unrestricted
      AUTOPIPE_MA_WORKSPACE            Console workspace id for trace links (default: "default")
    """

    name = "managed_agents"

    def __init__(self, client: Any = None):
        import anthropic

        self.client: Any = client or anthropic.Anthropic()
        self.sandbox = os.environ.get("AUTOPIPE_MA_SANDBOX", "cloud")
        self.state_path = autopipe_home() / "managed_agents.json"
        self._lock = threading.Lock()
        self._worker: _SelfHostedDispatcher | None = None

    # -- setup (once) -----------------------------------------------------------------------------------
    def _state(self) -> dict[str, Any]:
        return json.loads(self.state_path.read_text()) if self.state_path.exists() else {}

    def _save(self, st: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(st, indent=2))

    def ensure_agent(self, d: AgentDefinition) -> dict[str, Any]:
        with self._lock:
            st = self._state()
            rec = st.get("agents", {}).get(d.kind)
            body = dict(name=d.name, model={"id": d.model, "effort": d.effort}, system=d.system,
                        tools=[_toolset(d.web), *({"type": "custom", **t} for t in d.custom_tools)],
                        metadata={"autopipe_kind": d.kind, "config_hash": d.config_hash()})
            if rec is None:
                a = self.client.beta.agents.create(**body)
                rec = {"id": a.id, "version": a.version, "config_hash": d.config_hash()}
            elif rec["config_hash"] != d.config_hash():
                a = self.client.beta.agents.update(rec["id"], version=rec["version"], **body)
                rec = {"id": a.id, "version": a.version, "config_hash": d.config_hash()}
            st.setdefault("agents", {})[d.kind] = rec
            self._save(st)
            return rec

    def ensure_environment(self) -> str:
        if os.environ.get("AUTOPIPE_MA_ENVIRONMENT_ID"):
            return os.environ["AUTOPIPE_MA_ENVIRONMENT_ID"]
        if self.sandbox == "self_hosted":
            raise RuntimeError("self_hosted sandboxes need AUTOPIPE_MA_ENVIRONMENT_ID and ANTHROPIC_ENVIRONMENT_KEY "
                               "(create the environment, then generate its key in the Console)")
        with self._lock:
            st = self._state()
            if "environment_id" not in st:
                if os.environ.get("AUTOPIPE_MA_NETWORK") == "unrestricted":
                    net: dict[str, Any] = {"type": "unrestricted"}
                else:
                    net = {"type": "limited", "allow_package_managers": True,
                           "allowed_hosts": list(RESEARCH_HOSTS)}
                env = self.client.beta.environments.create(name="autopipe-agents",
                                                           config={"type": "cloud", "networking": net})
                st["environment_id"] = env.id
                self._save(st)
            return str(st["environment_id"])

    # -- sessions -----------------------------------------------------------------------------------------
    def create_session(self, definition: AgentDefinition, *, title: str, message: Callable[[SessionHandle], str],
                       budget_usd: float, inputs: dict[str, Path], metadata: dict[str, str],
                       local_workspace: Path) -> SessionHandle:
        agent = self.ensure_agent(definition)
        env_id = self.ensure_environment()
        resources: list[dict[str, Any]] = []
        if self.sandbox == "cloud":
            data_root, outputs_root, workspace = "/mnt/session/uploads", "/mnt/session/outputs", "/workspace"
            for rel, local in inputs.items():
                with open(local, "rb") as fh:
                    f = self.client.beta.files.upload(file=(Path(local).name, fh))
                resources.append({"type": "file", "file_id": f.id, "mount_path": "/" + rel.lstrip("/")})
        else:
            local_workspace.mkdir(parents=True, exist_ok=True)
            data = local_workspace / "data"
            for rel, local in inputs.items():
                dst = data / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                if not dst.exists():
                    shutil.copy2(local, dst)
            (local_workspace / "outputs").mkdir(exist_ok=True)
            data_root, outputs_root, workspace = str(data), str(local_workspace / "outputs"), str(local_workspace)
        handle = SessionHandle("", data_root, outputs_root, workspace,
                               submit="archive" if self.sandbox == "cloud" else "path")
        s = self.client.beta.sessions.create(
            agent={"type": "agent", "id": agent["id"], "version": agent["version"]},
            environment_id=env_id, title=title[:200], metadata=dict(list(metadata.items())[:8]),
            budget={"type": "limit", "max_list_cost": {"amount": str(max(1, int(round(budget_usd * 100)))),
                                                       "currency": "USD"}},
            **({"resources": resources} if resources else {}),
            initial_events=[{"type": "user.message", "content": [{"type": "text", "text": message(handle)}]}],
        )
        handle.id = s.id
        ws = os.environ.get("AUTOPIPE_MA_WORKSPACE", "default")
        handle.trace_url = f"https://platform.claude.com/workspaces/{ws}/sessions/{s.id}"
        if self.sandbox == "self_hosted":
            self._dispatcher().register(s.id, local_workspace)
        return handle

    def _dispatcher(self) -> _SelfHostedDispatcher:
        if self._worker is None:
            self._worker = _SelfHostedDispatcher(self.ensure_environment())
            self._worker.start()
        return self._worker

    def events(self, session_id: str) -> Iterator[AgentEvent]:
        """History first, then the live stream, deduplicated by event id (lossless reconnect). Ends when the
        session is idle for a reason other than `requires_action`, or terminated. Reconnects on dropped streams."""
        seen: set[str] = set()
        while True:
            try:
                with self.client.beta.sessions.events.stream(session_id=session_id) as stream:
                    for ev in self._history(session_id):
                        if ev.id in seen:
                            continue
                        seen.add(ev.id)
                        n = _normalise(ev)
                        yield n
                    # history may already end in a terminal state
                    st = self.client.beta.sessions.retrieve(session_id)
                    if st.status == "terminated":
                        return
                    for ev in stream:
                        eid = getattr(ev, "id", "") or ""
                        if eid and eid in seen:
                            continue
                        if eid:
                            seen.add(eid)
                        n = _normalise(ev)
                        yield n
                        if n.type == "terminated" or (n.type == "idle" and n.stop_reason != "requires_action"):
                            return
            except GeneratorExit:
                raise
            except Exception as e:  # dropped stream: back off and reconnect with consolidation
                yield AgentEvent(id="", type="other", text=f"stream reconnect after {type(e).__name__}: {e}")
                time.sleep(3)

    def _history(self, session_id: str) -> list[Any]:
        out = []
        for ev in self.client.beta.sessions.events.list(session_id=session_id):  # SDK auto-paginates
            out.append(ev)
        return out

    def send_tool_result(self, session_id: str, tool_use_id: str, text: str) -> None:
        self.client.beta.sessions.events.send(session_id=session_id, events=[{
            "type": "user.custom_tool_result", "custom_tool_use_id": tool_use_id,
            "content": [{"type": "text", "text": text}], "is_error": text.startswith("error:")}])

    def confirm_tool(self, session_id: str, tool_use_id: str, allow: bool) -> None:
        self.client.beta.sessions.events.send(session_id=session_id, events=[{
            "type": "user.tool_confirmation", "tool_use_id": tool_use_id, "result": "allow" if allow else "deny",
            **({} if allow else {"deny_message": "Not allowed by the user. Find another way."})}])

    def send_message(self, session_id: str, text: str) -> None:
        self.client.beta.sessions.events.send(session_id=session_id, events=[{
            "type": "user.message", "content": [{"type": "text", "text": text}]}])

    def interrupt(self, session_id: str) -> None:
        self.client.beta.sessions.events.send(session_id=session_id, events=[{"type": "user.interrupt"}])

    def set_budget(self, session_id: str, usd: float) -> None:
        self.client.beta.sessions.update(session_id, budget={
            "type": "limit", "max_list_cost": {"amount": str(int(round(usd * 100))), "currency": "USD"}})

    def cost_usd(self, session_id: str) -> float:
        s = self.client.beta.sessions.retrieve(session_id)
        lc = getattr(getattr(s, "usage", None), "list_cost", None)
        return int(lc.amount) / 100.0 if lc is not None else 0.0

    def fetch_output(self, session_id: str, name: str, dest: Path) -> Path:
        name = Path(name).name
        if self.sandbox == "self_hosted":
            src = Path(self._dispatcher().workspace(session_id)) / "outputs" / name
            if not src.exists():
                raise FileNotFoundError(f"{name} not found in the session's outputs directory")
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
            return dest
        for _ in range(5):  # outputs are indexed a few seconds after they are written
            files = self.client.beta.files.list(scope_id=session_id, betas=["managed-agents-2026-04-01"])
            match = [f for f in files.data if f.filename == name]
            if match:
                dest.parent.mkdir(parents=True, exist_ok=True)
                self.client.beta.files.download(match[-1].id).write_to_file(str(dest))
                return dest
            time.sleep(2)
        raise FileNotFoundError(f"{name} not found among the session's output files (write it to "
                                "/mnt/session/outputs/ before submitting)")


def _normalise(ev: Any) -> AgentEvent:
    t = getattr(ev, "type", "")
    eid = getattr(ev, "id", "") or ""
    if t == "agent.message":
        text = "".join(getattr(b, "text", "") for b in (getattr(ev, "content", None) or []))
        return AgentEvent(eid, "message", text=text, raw_type=t)
    if t == "agent.custom_tool_use":
        return AgentEvent(eid, "custom_tool_use", name=ev.name, input=dict(ev.input or {}), raw_type=t)
    if t in ("agent.tool_use", "agent.mcp_tool_use"):
        kind = "permission_ask" if getattr(ev, "evaluated_permission", None) == "ask" else "tool_use"
        inp = getattr(ev, "input", None) or {}
        return AgentEvent(eid, kind, name=getattr(ev, "name", ""), input=dict(inp) if isinstance(inp, dict) else {},
                          raw_type=t)
    if t in ("agent.tool_result", "agent.mcp_tool_result"):
        return AgentEvent(eid, "tool_result", raw_type=t)
    if t == "session.status_idle":
        sr = getattr(getattr(ev, "stop_reason", None), "type", None)
        return AgentEvent(eid, "idle", stop_reason=sr, raw_type=t)
    if t == "session.status_terminated":
        return AgentEvent(eid, "terminated", raw_type=t)
    if t == "session.error":
        return AgentEvent(eid, "error", text=str(getattr(ev, "error", "") or ev), raw_type=t)
    if t == "session.usage":
        lc = getattr(ev, "list_cost", None) or getattr(getattr(ev, "usage", None), "list_cost", None)
        return AgentEvent(eid, "usage", cost_usd=int(lc.amount) / 100.0 if lc is not None else None, raw_type=t)
    return AgentEvent(eid, "other", raw_type=t)


class _SelfHostedDispatcher(threading.Thread):
    """Claims work for our self-hosted environment and runs each session's tools in its own workspace.

    Uses ANTHROPIC_ENVIRONMENT_KEY (scoped to this environment's work queue). Tool calls run on this host:
    run the platform on a dedicated GPU worker host, not on a machine holding other secrets.
    """

    def __init__(self, environment_id: str):
        super().__init__(name="autopipe-ma-worker", daemon=True)
        self.environment_id = environment_id
        self.key = os.environ.get("ANTHROPIC_ENVIRONMENT_KEY", "")
        if not self.key:
            raise RuntimeError("ANTHROPIC_ENVIRONMENT_KEY is required for self_hosted sandboxes")
        self._map: dict[str, Path] = {}
        self._lock = threading.Lock()

    def register(self, session_id: str, workspace: Path) -> None:
        with self._lock:
            self._map[session_id] = workspace

    def workspace(self, session_id: str) -> Path:
        with self._lock:
            return self._map.get(session_id, autopipe_home() / "agent_workspaces" / session_id)

    def run(self) -> None:
        import asyncio

        asyncio.run(self._loop())

    async def _loop(self) -> None:
        import asyncio

        from anthropic import AsyncAnthropic

        async with AsyncAnthropic(auth_token=self.key) as client:
            tasks: set[asyncio.Task[Any]] = set()
            async for work in client.beta.environments.work.poller(
                    environment_id=self.environment_id, environment_key=self.key, reclaim_older_than_ms=5000,
                    auto_stop=False):
                if getattr(work.data, "type", "session") != "session":
                    continue
                ws = self.workspace(work.data.id)
                ws.mkdir(parents=True, exist_ok=True)
                worker = client.beta.environments.work.worker(workdir=str(ws))
                t = asyncio.create_task(worker.handle_item(
                    work_id=work.id, environment_id=self.environment_id, session_id=work.data.id,
                    environment_key=self.key, work_secret=work.secret))
                tasks.add(t)
                t.add_done_callback(tasks.discard)


# ================================================================================================ scripted
@dataclass
class Call:
    """A script yields Call(name, input) to invoke a custom tool and receives the tool result text back."""

    name: str
    input: dict[str, Any]


@dataclass
class Say:
    text: str


@dataclass
class Cost:
    usd: float


class Interrupted(Exception):
    pass


@dataclass
class ScriptCtx:
    session_id: str
    message: str
    data_root: Path
    outputs_root: Path
    workspace: Path
    metadata: dict[str, str]
    inbox: list[str] = field(default_factory=list)  # user messages sent while running (steering)


Script = Callable[[ScriptCtx], Generator[Call | Say | Cost, str | None, None]]


@dataclass
class _ScriptedSession:
    ctx: ScriptCtx
    gen: Generator[Call | Say | Cost, str | None, None]
    budget: float
    cost: float = 0.0
    results: queue.Queue[str | None] = field(default_factory=queue.Queue)
    pending: Call | None = None
    done: bool = False
    interrupted: bool = False
    paused: bool = False
    n: int = 0


class ScriptedPlatform:
    """Runs Python generator scripts as if they were agent sessions (same events, tools, budgets, steering)."""

    name = "scripted"

    def __init__(self, scripts: dict[str, Script], root: Path | None = None):
        self.scripts = scripts
        self.root = root or autopipe_home() / "scripted_sessions"
        self.sessions: dict[str, _ScriptedSession] = {}
        self._lock = threading.Lock()

    def create_session(self, definition: AgentDefinition, *, title: str, message: Callable[[SessionHandle], str],
                       budget_usd: float, inputs: dict[str, Path], metadata: dict[str, str],
                       local_workspace: Path) -> SessionHandle:
        sid = "sesn_scripted_" + hashlib.sha256(f"{title}{time.time_ns()}".encode()).hexdigest()[:12]
        ws = local_workspace
        data, outputs = ws / "data", ws / "outputs"
        for rel, local in inputs.items():
            dst = data / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(local, dst)
        outputs.mkdir(parents=True, exist_ok=True)
        handle = SessionHandle(sid, str(data), str(outputs), str(ws), trace_url=None)
        ctx = ScriptCtx(sid, message(handle), data, outputs, ws, metadata)
        script = self.scripts[definition.kind]
        with self._lock:
            self.sessions[sid] = _ScriptedSession(ctx, script(ctx), budget_usd)
        return handle

    def events(self, session_id: str) -> Iterator[AgentEvent]:
        s = self.sessions[session_id]
        to_send: str | None = None
        first = s.n == 0 and s.pending is None
        if s.pending is not None:  # resuming after a pause: wait for the pending tool's result
            yield AgentEvent(self._eid(s), "custom_tool_use", name=s.pending.name, input=s.pending.input)
            to_send = self._wait_result(s)
            if to_send is None:
                return
        elif not first and s.done:
            yield AgentEvent(self._eid(s), "idle", stop_reason="end_turn")
            return
        while True:
            if s.cost >= s.budget:
                s.paused = True
                yield AgentEvent(self._eid(s), "usage", cost_usd=s.cost)
                yield AgentEvent(self._eid(s), "idle", stop_reason="budget_reached")
                return
            try:
                if s.interrupted:
                    s.interrupted = False
                    item = s.gen.throw(Interrupted())
                elif first:
                    first = False
                    item = next(s.gen)
                else:
                    item = s.gen.send(to_send)
            except (StopIteration, Interrupted):
                s.done = True
                yield AgentEvent(self._eid(s), "usage", cost_usd=s.cost)
                yield AgentEvent(self._eid(s), "idle", stop_reason="end_turn")
                return
            to_send = None
            if isinstance(item, Cost):
                s.cost += item.usd
            elif isinstance(item, Say):
                yield AgentEvent(self._eid(s), "message", text=item.text)
            else:
                s.pending = item
                yield AgentEvent(self._eid(s), "custom_tool_use", name=item.name, input=item.input)
                to_send = self._wait_result(s)
                if to_send is None:  # interrupted while waiting
                    continue

    def _wait_result(self, s: _ScriptedSession) -> str | None:
        while True:
            try:
                r = s.results.get(timeout=0.2)
            except queue.Empty:
                if s.interrupted:
                    return None
                continue
            s.pending = None
            return r

    def _eid(self, s: _ScriptedSession) -> str:
        s.n += 1
        return f"{s.ctx.session_id}_e{s.n}"

    def send_tool_result(self, session_id: str, tool_use_id: str, text: str) -> None:
        self.sessions[session_id].results.put(text)

    def confirm_tool(self, session_id: str, tool_use_id: str, allow: bool) -> None:
        pass

    def send_message(self, session_id: str, text: str) -> None:
        self.sessions[session_id].ctx.inbox.append(text)

    def interrupt(self, session_id: str) -> None:
        self.sessions[session_id].interrupted = True

    def set_budget(self, session_id: str, usd: float) -> None:
        s = self.sessions[session_id]
        if usd <= s.cost:
            raise ValueError("new budget must exceed the consumed cost")
        s.budget, s.paused = usd, False

    def cost_usd(self, session_id: str) -> float:
        return self.sessions[session_id].cost

    def fetch_output(self, session_id: str, name: str, dest: Path) -> Path:
        src = self.sessions[session_id].ctx.outputs_root / Path(name).name
        if not src.exists():
            raise FileNotFoundError(f"{name} not found in outputs")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
        return dest


def default_platform(provider: str = "claude", harness: str = "default") -> AgentPlatform:
    """`claude`: Managed Agents when credentials are present and offline mode is off. `chatgpt`: a local agent loop
    on the user's ChatGPT plan (needs `autopipe login --chatgpt`). AUTOPIPE_AGENT_PLATFORM=scripted-demo selects
    the scripted demo agents instead (neither Claude nor ChatGPT; for UI work and the browser test)."""
    from autopipe.registry import _anthropic_credentials

    if os.environ.get("AUTOPIPE_AGENT_PLATFORM") == "scripted-demo":
        from autopipe.research.demo import demo_platform

        return demo_platform()

    if harness not in ("default", "managed", "hermes", "loop"):
        raise RuntimeError(f"unknown agent harness {harness!r} (default, managed, hermes or loop)")
    if provider == "chatgpt" and harness == "managed":
        raise RuntimeError("Managed Agents runs Claude only: pick the hermes or loop harness for ChatGPT")
    if provider == "claude" and harness == "loop":
        raise RuntimeError("the built-in loop is for ChatGPT only: pick managed or hermes for Claude")
    if harness == "hermes" or (provider == "chatgpt" and harness == "default" and _hermes_ready()):
        from autopipe.research.hermes_platform import HermesPlatform

        if os.environ.get("AUTOPIPE_OFFLINE") == "1":
            raise RuntimeError("agentic research needs a model: unset AUTOPIPE_OFFLINE")
        hp = HermesPlatform(provider)
        hp.check()
        return hp
    if provider == "chatgpt":
        from autopipe.chatgpt_auth import SIGN_IN_COMMAND, default_auth
        from autopipe.research.chatgpt_platform import ChatGPTPlatform

        if os.environ.get("AUTOPIPE_OFFLINE") == "1":
            raise RuntimeError("agentic research needs a model: unset AUTOPIPE_OFFLINE")
        auth = default_auth()
        if not auth.signed_in():
            raise RuntimeError(f"agentic research on ChatGPT needs a ChatGPT sign-in with plan usage allowed: run "
                               f"`{SIGN_IN_COMMAND}` (or \"Continue with ChatGPT\" in the web UI)")
        return ChatGPTPlatform(auth)
    if provider != "claude":
        raise RuntimeError(f"unknown agent provider {provider!r} (claude or chatgpt)")

    if os.environ.get("AUTOPIPE_OFFLINE") == "1" or not _anthropic_credentials():
        raise RuntimeError("agentic research needs Claude credentials: sign in with `autopipe login` (or set "
                           "ANTHROPIC_API_KEY), and unset AUTOPIPE_OFFLINE")
    return ManagedAgentsPlatform()


def _hermes_ready() -> bool:
    """Is Hermes set up, with somewhere to run agents' commands? (The default harness falls back otherwise.)"""
    from autopipe.research.hermes_platform import _docker_ok, hermes_status

    if not hermes_status()["available"]:
        return False
    sandbox = os.environ.get("AUTOPIPE_HERMES_SANDBOX", "").strip().lower()
    return sandbox == "local" or (sandbox in ("", "docker") and _docker_ok())
