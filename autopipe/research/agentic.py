"""Agentic research: a Researcher session proposes approaches; one long-running Engineer session per approach
builds real code and iterates against the platform's scorer.

    Researcher  --submit_research-->  candidates (validated, baseline required)
    Engineer i  --submit_candidate--> score_submission (dev shown, test hidden) --> experiment row --> feedback
                --ask_human-------->  questions inbox (auto mode: "use your best judgment")
                --finish----------->  done

A control thread per run delivers human steering (messages, interrupts, budget raises) from the DB to the
sessions, meters spend, and stops every session on budget exhaustion, the wall-clock deadline or a stop request.
All state lives in the DB (agent_sessions, agent_messages, experiments), so the API can run in another process.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, ValidationError, field_validator

from autopipe.contracts import (
    BudgetUsage,
    Candidate,
    ExperimentRecord,
    ExperimentStatus,
    TaskSpec,
)
from autopipe.contracts.outputs import DataProfile
from autopipe.evals.versioning import EvalSet
from autopipe.orchestrator.scheduler import BudgetMeter
from autopipe.research.contract import contract_text
from autopipe.research.platform import AgentDefinition, AgentEvent, AgentPlatform, SessionHandle, safe_extract
from autopipe.research.scoring import JobRunner, ScoringError, feedback_for_agent, score_submission
from autopipe.runner.backends import JobBackend
from autopipe.storage.db import DB, new_id

log = logging.getLogger("autopipe.agentic")
PROMPTS = Path(__file__).with_name("prompts")
AUTO_ANSWER = ("No human is available for this run (automatic mode). Use your best judgment, state the assumption "
               "in NOTES.md and continue.")
NO_ANSWER = "No answer from the user in time. Use your best judgment, state the assumption in NOTES.md and continue."


# ================================================================================================ tool schemas
class ProposedCandidate(BaseModel):
    id: str = Field(pattern=r"^cand_[A-Za-z0-9_]+$")
    family: Literal["baseline", "composition", "finetune"]
    title: str = Field(min_length=3)
    approach: str = Field(min_length=20, description="What to build, with concrete models / libraries")
    hypothesis: str = Field(min_length=10, description="Why it should work, and on which slice of the data")
    references: list[str] = Field(default_factory=list)
    expected_cost: Literal["low", "medium", "high"] = "medium"
    expected_quality: Literal["low", "medium", "high"] = "medium"


class ResearchSubmission(BaseModel):
    notes_md: str = Field(min_length=20, description="Research notes: what you found and why these candidates")
    candidates: list[ProposedCandidate] = Field(min_length=3, max_length=6)

    @field_validator("candidates")
    @classmethod
    def _one_baseline(cls, v: list[ProposedCandidate]) -> list[ProposedCandidate]:
        if sum(c.family == "baseline" for c in v) != 1:
            raise ValueError("exactly one candidate must have family 'baseline'")
        if len({c.id for c in v}) != len(v):
            raise ValueError("candidate ids must be unique")
        return v

    def to_candidates(self) -> list[Candidate]:
        return [Candidate(id=c.id, family=c.family, description=f"{c.title}: {c.approach}", blocks=[],
                          expected_cost=c.expected_cost, expected_quality=c.expected_quality,
                          rationale=c.hypothesis + ("\n\nReferences: " + "; ".join(c.references)
                                                    if c.references else ""))
                for c in self.candidates]


ASK_HUMAN = {"name": "ask_human", "description": (
    "Ask the user a question and wait for the answer. Only for decisions that need them (label definitions, "
    "licences, priorities). In automatic runs you get an instruction to use your best judgment instead."),
    "input_schema": {"type": "object", "properties": {
        "question": {"type": "string"}, "context": {"type": "string", "description": "What you found, briefly"},
        "options": {"type": "array", "items": {"type": "string"}}}, "required": ["question"]}}

SUBMIT_RESEARCH = {"name": "submit_research", "description": (
    "Submit 3-6 candidate approaches (exactly one with family 'baseline') and your research notes. Returns "
    "'accepted' or a validation error to fix."),
    "input_schema": ResearchSubmission.model_json_schema()}

SUBMIT_CANDIDATE = {"name": "submit_candidate", "description": (
    "Score the current version of your candidate. Pass `path` (the candidate directory, relative to your working "
    "directory) or `archive` (a .tar.gz you wrote to the outputs directory), as your first message says. Returns "
    "dev-split metrics, constraint violations and the worst dev cases; the hidden test split is never shown."),
    "input_schema": {"type": "object", "properties": {
        "path": {"type": "string"}, "archive": {"type": "string"},
        "hypothesis": {"type": "string", "description": "What this version changes and what you expect"}},
        "required": ["hypothesis"]}}

FINISH = {"name": "finish", "description": "Stop working on this candidate. Call once, with a short summary.",
          "input_schema": {"type": "object", "properties": {"summary": {"type": "string"}},
                           "required": ["summary"]}}


def researcher_definition() -> AgentDefinition:
    return AgentDefinition("researcher", "AutoPipe researcher", (PROMPTS / "researcher.md").read_text(),
                           [SUBMIT_RESEARCH, ASK_HUMAN], web=True)


def engineer_definition() -> AgentDefinition:
    return AgentDefinition("engineer", "AutoPipe engineer", (PROMPTS / "engineer.md").read_text(),
                           [SUBMIT_CANDIDATE, ASK_HUMAN, FINISH], web=True)


# ================================================================================================ helpers
def session_inputs(dev: EvalSet, train_pool: list[str], max_train: int = 50) -> tuple[dict[str, Path], list[dict]]:
    """Files given to agents: dev media (+ labels), and unlabelled training media. Never the test split."""
    files: dict[str, Path] = {}
    labels: list[dict[str, Any]] = []
    for it in dev.items:
        m = Path(it.media)
        if m.is_dir():
            for f in sorted(p for p in m.rglob("*") if p.is_file()):
                files[f"dev/{m.name}/{f.relative_to(m)}"] = f
            rel = f"dev/{m.name}"
        else:
            rel = f"dev/{m.name}"
            files[rel] = m
        labels.append({"item_id": it.item_id, "file": rel, "stratum": it.stratum, "inputs": it.inputs,
                       "reference": it.labels})
    for p in train_pool[:max_train]:
        files[f"train/{Path(p).name}"] = Path(p)
    return files, labels


def _brief(spec: TaskSpec) -> str:
    return yaml.safe_dump(spec.model_dump(mode="json", by_alias=True, exclude={"budget"}), sort_keys=False)


def researcher_message(spec: TaskSpec, profile: DataProfile, labels: list[dict], h: SessionHandle) -> str:
    return f"""# Task
```yaml
{_brief(spec)}```

# Data profile
```json
{json.dumps(profile.model_dump(mode="json"), default=str)[:6000]}
```

# Labelled dev examples
The dev split is under `{h.data_root}/dev/` and its labels are in `{h.data_root}/dev_labels.json`
({len(labels)} items). Unlabelled training media, if any, is under `{h.data_root}/train/`.

Propose the candidates and call `submit_research`.
"""


def engineer_message(spec: TaskSpec, cand: Candidate, labels: list[dict], n_train: int, max_subs: int,
                     h: SessionHandle) -> str:
    if h.submit == "archive":
        how = (f"Pack the candidate directory and write the archive to `{h.outputs_root}/`, e.g.\n"
               f"`tar czf {h.outputs_root}/sub_1.tar.gz -C candidate .`, then call "
               "`submit_candidate(archive=\"sub_1.tar.gz\", hypothesis=...)`. Use a new archive name each time.")
    else:
        how = (f"Work in `{h.workspace}`. Put the candidate in a directory there (e.g. `candidate/`) and call "
               "`submit_candidate(path=\"candidate\", hypothesis=...)`.")
    return f"""# Task
```yaml
{_brief(spec)}```

# Your candidate: `{cand.id}` ({cand.family.value})
{cand.description}

Hypothesis: {cand.rationale}

{contract_text(spec)}
## Data
- Dev split (labelled, for error analysis): `{h.data_root}/dev/`, labels in `{h.data_root}/dev_labels.json`
  ({len(labels)} items; `reference` is the expected output for each `file`).
- Unlabelled training media: `{h.data_root}/train/` ({n_train} files).
- A hidden test split is scored by the platform on every submission. You never see it.

## Submitting
{how}
You have at most {max_subs} submissions. The hidden test score of your best submission decides whether your
approach wins.
"""


def _dir_hash(d: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(x for x in d.rglob("*") if x.is_file() and ".venv" not in x.parts and "__pycache__" not in x.parts):
        h.update(str(p.relative_to(d)).encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ================================================================================================ supervisor
class AgenticResearch:
    """Runs the Researcher and the Engineers of one run. Blocking; call from the orchestrator's worker."""

    def __init__(self, db: DB, run_id: str, platform: AgentPlatform, spec: TaskSpec, run_dir: Path,
                 meter: BudgetMeter, backend: JobBackend, auto: bool, opts: dict[str, Any],
                 stop_check: Callable[[], bool], data_version: str, eval_version: str):
        self.db, self.run_id, self.platform, self.spec, self.run_dir = db, run_id, platform, spec, run_dir
        self.meter, self.backend, self.auto, self.opts = meter, backend, auto, opts
        self.stop_check, self.data_version, self.eval_version = stop_check, data_version, eval_version
        self.lock = threading.RLock()  # guards meter + DB usage writes
        self.base_api = meter.usage.api_usd  # spend before agents started
        self.stop_reason: str | None = None
        self._engineer_ctx: dict[str, Any] | None = None
        self.wake: dict[str, threading.Event] = {}
        self.threads: dict[str, threading.Thread] = {}
        self.handles: dict[str, SessionHandle] = {}
        self.max_subs = int(opts.get("max_submissions", 8))
        self.ask_timeout_s = float(opts.get("ask_timeout_s", 1800))
        self.scoring_sem = threading.Semaphore(max(1, int(opts.get("parallelism", 2))))
        # agents get 90% of the remaining wall clock (the rest is for Gate 2 and packaging) unless told otherwise
        left = max(0.0, spec.budget.wall_clock_hours * 3600 - meter.usage.wall_clock_s)
        self.deadline = time.time() + min(0.9 * left, float(opts.get("agent_wall_hours") or 1e9) * 3600)

    # ---------------------------------------------------------------------------------------- accounting
    def _agent_costs(self) -> float:
        return sum(float(a["cost_usd"] or 0) for a in self.db.list_agents(self.run_id))

    def _sync_usage(self) -> BudgetUsage:
        with self.lock:
            for a in self.db.list_agents(self.run_id):
                if a["session_id"] and a["status"] not in ("finished", "failed", "stopped"):
                    try:
                        c = self.platform.cost_usd(a["session_id"])
                    except Exception:
                        continue
                    if c > float(a["cost_usd"] or 0):
                        self.db.update_agent(a["id"], cost_usd=round(c, 4))
            self.meter.checkpoint()
            self.meter.usage.api_usd = self.base_api + self._agent_costs()
            self.db.update_run(self.run_id, usage_json=self.meter.usage.model_dump())
            return self.meter.usage

    def _should_stop(self) -> str | None:
        if self.stop_reason:
            return self.stop_reason
        if self.stop_check():
            return "stopped by user"
        with self.lock:
            r = self.meter.exceeded(self.meter.projected({}))
        if r:
            return r
        if time.time() > self.deadline:
            return "agent time limit reached"
        return None

    def _remaining_api(self) -> float:
        return max(0.0, self.spec.budget.api_usd - self.meter.usage.api_usd)

    # ---------------------------------------------------------------------------------------- researcher
    def research(self, profile: DataProfile, dev: EvalSet, train_pool: list[str]) -> tuple[list[Candidate], str]:
        files, labels = session_inputs(dev, train_pool, int(self.opts.get("max_train_files", 50)))
        ws = self.run_dir / "agents" / "researcher"
        lab = ws / "_inputs" / "dev_labels.json"
        lab.parent.mkdir(parents=True, exist_ok=True)
        lab.write_text(json.dumps(labels, indent=1, default=str))
        budget = float(self.opts.get("researcher_budget_usd") or min(10.0, self._remaining_api() * 0.15))
        aid = self.db.create_agent(self.run_id, "", "researcher", self.platform.name, budget, workspace=str(ws))
        h = self.platform.create_session(
            researcher_definition(), title=f"{self.spec.task_id} researcher", budget_usd=budget,
            inputs={**files, "dev_labels.json": lab}, metadata={"run_id": self.run_id, "role": "researcher"},
            local_workspace=ws, message=lambda h: researcher_message(self.spec, profile, labels, h))
        self.db.update_agent(aid, session_id=h.id, trace_url=h.trace_url, status="running")
        self.db.log(self.run_id, "agent", "researcher session started", {"agent_id": aid, "session": h.id,
                                                                          "trace_url": h.trace_url})
        result: ResearchSubmission | None = None

        def on_tool(ev: AgentEvent) -> str:
            nonlocal result
            if ev.name == "submit_research":
                try:
                    result = ResearchSubmission.model_validate(ev.input)
                except ValidationError as e:
                    return "error: " + str(e)[:3000]
                return "accepted. Your work is done: end your turn."
            if ev.name == "ask_human":
                return self._ask(aid, ev.input)
            return f"error: unknown tool {ev.name}"

        self.handles[aid] = h
        over = threading.Event()
        ctl = threading.Thread(target=self._control_loop, args=(over.is_set,), daemon=True)
        ctl.start()
        try:
            status = self._drive(aid, h.id, on_tool, done=lambda: result is not None, nudges=2)
        finally:
            over.set()
            ctl.join(timeout=10)
        self._sync_usage()
        self._expire_questions()
        close = getattr(self.platform, "close", None)
        if close is not None:
            close(h.id)
        if result is None:
            self.db.update_agent(aid, status="failed")
            raise RuntimeError(f"researcher ended without an accepted submission ({status})")
        self.db.update_agent(aid, status="finished", data_json={"candidates": [c.id for c in result.candidates]})
        return result.to_candidates(), result.notes_md

    # ---------------------------------------------------------------------------------------- engineers
    def engineer(self, candidates: list[Candidate], dev: EvalSet, test: EvalSet, train_pool: list[str]) -> str:
        """Run one engineer per candidate until all finish or the run must stop. Returns the stop reason."""
        files, labels = session_inputs(dev, train_pool, int(self.opts.get("max_train_files", 50)))
        existing = {a["candidate_id"]: a for a in self.db.list_agents(self.run_id) if a["kind"] == "engineer"}
        per = float(self.opts.get("agent_budget_usd") or 0) or 0.9 * self._remaining_api() / max(1, len(candidates))
        self._engineer_ctx = {"candidates": candidates, "files": files, "labels": labels, "dev": dev, "test": test,
                              "train_pool": train_pool}
        for cand in candidates:
            a = existing.get(cand.id)
            if a and a["status"] in ("finished", "failed", "stopped"):
                continue
            if a is None:
                aid = self.db.create_agent(self.run_id, cand.id, "engineer", self.platform.name, round(per, 2),
                                           workspace=str(self.run_dir / "agents" / cand.id))
            else:  # reattach after a restart: answered tool calls are skipped by event id
                aid = a["id"]
            self._start_engineer(aid, cand, files, labels, dev, test, train_pool)
        self._control_loop(lambda: not any(t.is_alive() for t in list(self.threads.values())))
        for t in list(self.threads.values()):
            t.join(timeout=30)
        self._sync_usage()
        self._expire_questions()
        self._close_sessions()
        return self.stop_reason or "all engineers finished"

    def _close_sessions(self) -> None:
        """Release local resources (sandbox containers) on platforms that hold them."""
        close = getattr(self.platform, "close", None)
        if close is None:
            return
        for a in self.db.list_agents(self.run_id):
            if a.get("session_id"):
                try:
                    close(a["session_id"])
                except Exception:
                    log.debug("could not close session %s", a["session_id"], exc_info=True)

    def _expire_questions(self) -> None:
        for m in self.db.agent_messages(self.run_id, direction="from_agent", status="open"):
            self.db.update_agent_message(m["id"], status="expired", answer="The agent stopped before an answer.")

    def _start_engineer(self, aid: str, cand: Candidate, files: dict[str, Path], labels: list[dict], dev: EvalSet,
                        test: EvalSet, train_pool: list[str]) -> None:
        def body() -> None:
            try:
                self._run_engineer(aid, cand, files, labels, dev, test, train_pool)
            except Exception as e:
                log.exception("engineer %s failed", aid)
                self.db.update_agent(aid, status="failed", last_message=f"{type(e).__name__}: {e}"[:2000])
                self.db.log(self.run_id, "agent", f"{cand.id}: engineer failed: {e}", {"agent_id": aid})

        self.wake[aid] = threading.Event()
        t = threading.Thread(target=body, name=f"engineer-{cand.id}", daemon=True)
        self.threads[aid] = t
        t.start()

    def _run_engineer(self, aid: str, cand: Candidate, files: dict[str, Path], labels: list[dict], dev: EvalSet,
                      test: EvalSet, train_pool: list[str]) -> None:
        a = self.db.get_agent(aid)
        ws = Path(a["workspace"])
        if not a["session_id"]:
            lab = ws / "_inputs" / "dev_labels.json"
            lab.parent.mkdir(parents=True, exist_ok=True)
            lab.write_text(json.dumps(labels, indent=1, default=str))
            n_train = sum(1 for k in files if k.startswith("train/"))
            h = self.platform.create_session(
                engineer_definition(), title=f"{self.spec.task_id} {cand.id}", budget_usd=float(a["budget_usd"]),
                inputs={**files, "dev_labels.json": lab},
                metadata={"run_id": self.run_id, "role": "engineer", "candidate": cand.id}, local_workspace=ws,
                message=lambda h: engineer_message(self.spec, cand, labels, n_train, self.max_subs, h))
            self.handles[aid] = h
            self.db.update_agent(aid, session_id=h.id, trace_url=h.trace_url, status="running",
                                 data_json={"handled": [], "submit": h.submit, "workspace": h.workspace})
            self.db.log(self.run_id, "agent", f"{cand.id}: engineer session started",
                        {"agent_id": aid, "session": h.id, "trace_url": h.trace_url})
        sid = self.db.get_agent(aid)["session_id"]
        finished = {"v": False}
        last_exp: dict[str, str | None] = {"id": None}
        prev = [e for e in self.db.list_experiments(self.run_id) if (e.config_json or {}).get("agent_id") == aid]
        if prev:
            last_exp["id"] = prev[-1].id

        def on_tool(ev: AgentEvent) -> str:
            if ev.name == "submit_candidate":
                return self._submit(aid, cand, ev.input, dev, test, last_exp)
            if ev.name == "ask_human":
                return self._ask(aid, ev.input)
            if ev.name == "finish":
                finished["v"] = True
                summary = str(ev.input.get("summary", ""))[:4000]
                self.db.update_agent(aid, last_message=summary)
                self.db.log(self.run_id, "agent", f"{cand.id}: finished: {summary[:300]}", {"agent_id": aid})
                return "ok. End your turn now."
            return f"error: unknown tool {ev.name}"

        status = self._drive(aid, sid, on_tool, done=lambda: finished["v"], nudges=2)
        cur = self.db.get_agent(aid)["status"]
        if cur not in ("failed", "stopped"):
            self.db.update_agent(aid, status=status)

    # ---------------------------------------------------------------------------------------- event loop
    def _drive(self, aid: str, sid: str, on_tool: Callable[[AgentEvent], str], done: Callable[[], bool],
               nudges: int) -> str:
        """Consume a session's events, answer custom tools, handle idle reasons. Returns the final status."""
        handled = set((self.db.get_agent(aid).get("data_json") or {}).get("handled", []))
        while True:
            stop_reason: str | None = None
            idle_text = ""
            for ev in self.platform.events(sid):
                if ev.type == "message" and ev.text.strip():
                    self.db.update_agent(aid, last_message=ev.text[-2000:])
                    self.db.add_agent_message(self.run_id, aid, "from_agent", "note", ev.text[-4000:])
                elif ev.type == "custom_tool_use":
                    if ev.id and ev.id in handled:
                        continue
                    try:
                        out = on_tool(ev)
                    except Exception as e:  # never leave the session waiting on a tool result
                        log.exception("tool %s failed", ev.name)
                        out = f"error: the platform failed to run {ev.name}: {type(e).__name__}: {e}"[:3000]
                    self.platform.send_tool_result(sid, ev.id, out)
                    if ev.id:
                        handled.add(ev.id)
                        d = dict(self.db.get_agent(aid).get("data_json") or {})
                        d["handled"] = sorted(handled)[-500:]
                        self.db.update_agent(aid, data_json=d)
                elif ev.type == "permission_ask" and ev.id not in handled:
                    # the server's auto policy could not decide: the human decides (automatic runs: refuse)
                    self.platform.confirm_tool(sid, ev.id, allow=self._ask_permission(aid, ev))
                    handled.add(ev.id)
                elif ev.type == "usage" and ev.cost_usd is not None:
                    fields: dict[str, Any] = {"cost_usd": round(ev.cost_usd, 4)}
                    if "model_calls" in ev.input:  # plan-billed platforms meter model calls, not dollars
                        d = dict(self.db.get_agent(aid).get("data_json") or {})
                        d.update(model_calls=ev.input["model_calls"], max_calls=ev.input.get("max_calls"))
                        fields["data_json"] = d
                    self.db.update_agent(aid, **fields)
                elif ev.type == "error":
                    self.db.log(self.run_id, "agent", f"session error: {ev.text[:300]}", {"agent_id": aid})
                elif ev.type == "terminated":
                    return "finished" if done() else "failed"
                elif ev.type == "idle":
                    stop_reason, idle_text = ev.stop_reason, ev.text
            reason = self._should_stop()
            if reason:
                return "stopped"
            if done():
                return "finished"
            if stop_reason == "budget_reached":
                self.db.update_agent(aid, status="budget_paused")
                self.db.add_agent_message(self.run_id, aid, "from_agent", "question",
                                          (idle_text + " " if idle_text else "") +
                                          "My session budget is used up. Raise it to let me continue, or leave it "
                                          "and I stop here.", {"type": "budget"})
                self.db.log(self.run_id, "agent", "session budget reached; waiting for a budget raise",
                            {"agent_id": aid})
                if self.auto or not self._wait_wake(aid):
                    return "finished"
                self.db.update_agent(aid, status="running")
                self.platform.send_message(sid, "Your budget was raised. Continue.")
                continue
            if stop_reason == "retries_exhausted":
                return "failed"
            if nudges > 0:  # ended its turn without finishing
                nudges -= 1
                self.platform.send_message(sid, "Continue: submit an improved version, or call `finish` if "
                                                "further iterations are unlikely to help.")
                continue
            return "finished"

    def _wait_wake(self, aid: str) -> bool:
        ev = self.wake.setdefault(aid, threading.Event())
        ev.clear()
        while not ev.wait(0.5):
            if self._should_stop():
                return False
        return True

    # ---------------------------------------------------------------------------------------- tools
    def _ask(self, aid: str, inp: dict[str, Any]) -> str:
        q = str(inp.get("question", "")).strip()
        if not q:
            return "error: question is empty"
        mid = self.db.add_agent_message(self.run_id, aid, "from_agent", "question", q,
                                        {"context": inp.get("context"), "options": inp.get("options")})
        self.db.log(self.run_id, "question", q[:300], {"agent_id": aid, "message_id": mid})
        if self.auto:
            self.db.update_agent_message(mid, status="answered", answer=AUTO_ANSWER, answered_at=datetime.now(UTC))
            return AUTO_ANSWER
        self.db.update_agent(aid, status="waiting_human")
        t0 = time.time()
        try:
            while time.time() - t0 < self.ask_timeout_s:
                m = self.db.get_agent_message(mid)
                if m["status"] == "answered":
                    return f"The user answered: {m['answer']}"
                if self._should_stop():
                    return "The run is stopping. Call `finish` now."
                time.sleep(0.5)
            self.db.update_agent_message(mid, status="expired", answer=NO_ANSWER)
            return NO_ANSWER
        finally:
            self.db.update_agent(aid, status="running")

    def _ask_permission(self, aid: str, ev: AgentEvent) -> bool:
        if self.auto:
            return False
        ans = self._ask(aid, {"question": f"The agent wants to run `{ev.name}`. Allow it? Answer yes or no.",
                              "context": json.dumps(ev.input, default=str)[:2000], "options": ["yes", "no"]})
        return ans.lower().removeprefix("the user answered:").strip().startswith(("y", "allow"))

    def _submit(self, aid: str, cand: Candidate, inp: dict[str, Any], dev: EvalSet, test: EvalSet,
                last_exp: dict[str, str | None]) -> str:
        a = self.db.get_agent(aid)
        if int(a["submissions"] or 0) >= self.max_subs:
            return f"error: submission limit ({self.max_subs}) reached. Call `finish`."
        if self._should_stop():
            return "error: the run is stopping. Call `finish`."
        n = int(a["submissions"] or 0) + 1
        sub_dir = self.run_dir / "agents" / cand.id / "submissions" / f"sub_{n:03d}"
        hyp = str(inp.get("hypothesis", ""))[:2000]
        sid = a["session_id"]
        try:
            src = self._materialise(sid, a, inp, sub_dir)
        except (ValueError, FileNotFoundError, OSError) as e:
            return f"error: could not read the submission: {e}"
        self.db.update_agent(aid, submissions=n)
        exp_id = new_id("exp")
        rec = ExperimentRecord(
            id=exp_id, run_id=self.run_id, candidate_id=cand.id, parent_id=last_exp["id"],
            config_json={"kind": "code", "agent_id": aid, "session_id": sid, "submission": n,
                         "candidate_dir": str(src), "hypothesis": hyp}, code_hash=_dir_hash(src),
            data_version=self.data_version, eval_version=self.eval_version, status=ExperimentStatus.running,
            started_at=datetime.now(UTC), notes=hyp)
        self.db.insert_experiment(rec)
        self.db.log(self.run_id, "experiment_started", f"{cand.id} submission {n}: {hyp[:200]}",
                    {"experiment_id": exp_id, "agent_id": aid})

        def on_compute(s: float) -> None:
            with self.lock:
                self.meter.usage.gpu_seconds += s

        runner = JobRunner(self.backend, on_compute=on_compute, should_stop=self._should_stop)
        try:
            with self.scoring_sem:
                score = score_submission(self.spec, src, dev, test, runner, sub_dir / "scoring", exp_id,
                                         gpus=int(self.opts.get("gpus_per_job", 0)),
                                         timeout_s=float(self.opts.get("scoring_timeout_s", 3600)))
        except (ScoringError, OSError, ValueError) as e:
            msg = str(e)[-3000:]
            self.db.update_experiment(exp_id, status=ExperimentStatus.failed, finished_at=datetime.now(UTC),
                                      notes=f"{hyp}\n\nFAILED: {msg}")
            self.db.log(self.run_id, "experiment_finished", f"{cand.id} submission {n} failed: {msg[:200]}",
                        {"experiment_id": exp_id, "status": "failed"})
            last_exp["id"] = exp_id
            return json.dumps({"status": "failed", "error": msg, "submissions_left": self.max_subs - n})
        art = sub_dir / "result.json"
        art.write_text(json.dumps({"per_item": score.test.per_item, "dev_per_item": score.dev.per_item},
                                  default=str))
        failed = score.import_error is not None
        metrics = {**score.test.metrics, "constraint_violations": score.test.violations,
                   "dev": score.dev.metrics, "dev_constraint_violations": score.dev.violations,
                   "snapshot_dir": score.snapshot_dir}
        self.db.update_experiment(exp_id, status=ExperimentStatus.failed if failed else ExperimentStatus.succeeded,
                                  finished_at=datetime.now(UTC), metrics_json=json.loads(json.dumps(metrics)),
                                  gpu_seconds=round(score.compute_seconds, 3), artifact_uri=str(art),
                                  notes=hyp + (f"\n\nFAILED: import error\n{score.import_error[-1500:]}"
                                               if failed and score.import_error else ""))
        best = max(float(a["best_dev"] or -1), score.dev.primary) if not failed else a["best_dev"]
        self.db.update_agent(aid, best_dev=best)
        self.db.log(self.run_id, "experiment_finished",
                    f"{cand.id} submission {n}: dev {score.dev.primary:.3f}" + (" (import error)" if failed else ""),
                    {"experiment_id": exp_id, "status": "failed" if failed else "succeeded",
                     "dev_primary": score.dev.primary})
        last_exp["id"] = exp_id
        fb = feedback_for_agent(score, self.spec)
        fb["submission"] = n
        fb["submissions_left"] = self.max_subs - n
        return json.dumps(fb, default=str)[:60000]

    def _materialise(self, sid: str, a: dict[str, Any], inp: dict[str, Any], sub_dir: Path) -> Path:
        """Turn the tool input into a local directory we own (a copy: the agent keeps editing its own)."""
        import shutil

        dest = sub_dir / "src"
        if inp.get("archive"):
            arc = self.platform.fetch_output(sid, str(inp["archive"]), sub_dir / "submission.tar.gz")
            return safe_extract(arc, dest)
        if inp.get("path"):
            ws = Path((a.get("data_json") or {}).get("workspace") or a["workspace"]).resolve()
            src = (ws / str(inp["path"])).resolve()
            if not src.is_relative_to(ws) or not src.is_dir():
                raise ValueError(f"{inp['path']!r} is not a directory inside your working directory")
            if dest.exists():
                shutil.rmtree(dest)
            shutil.copytree(src, dest, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".git"),
                            symlinks=False)
            return dest
        raise ValueError("pass `path` or `archive`")

    # ---------------------------------------------------------------------------------------- control
    def _control_loop(self, finished: Callable[[], bool], poll_s: float = 0.5) -> None:
        """Deliver human commands, meter spend, enforce limits. Returns when `finished()` or after stopping."""
        last_sync = 0.0
        stopping = False
        while not finished():
            self._deliver_commands()
            if time.time() - last_sync > 5:
                self._sync_usage()
                last_sync = time.time()
            reason = self._should_stop()
            if reason and not stopping:
                stopping = True
                self.stop_reason = reason
                self.db.log(self.run_id, "agent", f"stopping all agents: {reason}")
                for a in self.db.list_agents(self.run_id):
                    if a["session_id"] and a["status"] in ("running", "waiting_human", "budget_paused", "starting"):
                        try:
                            self.platform.interrupt(a["session_id"])
                        except Exception:
                            log.exception("interrupt failed")
                        self.db.update_agent(a["id"], status="stopped")
                    if a["id"] in self.wake:
                        self.wake[a["id"]].set()
            time.sleep(poll_s)

    def _deliver_commands(self) -> None:
        for m in self.db.agent_messages(self.run_id, direction="to_agent", status="pending"):
            a = self.db.get_agent(m["agent_id"])
            sid = a["session_id"]
            if not sid:
                continue  # not started yet; deliver later
            try:
                if m["kind"] == "message":
                    self.platform.send_message(sid, f"Message from the user: {m['text']}")
                    if a["status"] == "finished" and a["kind"] == "engineer":
                        self._reopen(a)
                elif m["kind"] == "interrupt":
                    self.platform.interrupt(sid)
                elif m["kind"] == "budget":
                    usd = float((m["data_json"] or {})["budget_usd"])
                    self.platform.set_budget(sid, usd)
                    self.db.update_agent(a["id"], budget_usd=usd)
                    if a["id"] in self.wake:
                        self.wake[a["id"]].set()
                self.db.update_agent_message(m["id"], status="delivered")
            except Exception as e:
                self.db.update_agent_message(m["id"], status="failed", answer=f"{type(e).__name__}: {e}"[:500])

    def _reopen(self, a: dict[str, Any]) -> None:
        """A message to a finished engineer restarts its supervision (the session resumes on the message)."""
        if a["id"] in self.threads and self.threads[a["id"]].is_alive():
            return
        ctx = self._engineer_ctx
        cands = {c.id: c for c in (ctx or {}).get("candidates", [])}
        if not ctx or a["candidate_id"] not in cands:
            return
        self.db.update_agent(a["id"], status="running")
        self._start_engineer(a["id"], cands[a["candidate_id"]], ctx["files"], ctx["labels"], ctx["dev"],
                             ctx["test"], ctx["train_pool"])
