"""Platform REST API (FastAPI). Handlers only read/write state; long work runs in the worker via JobBackend.

    POST /uploads                     multipart files -> {"data_dir"}
    POST /runs                        RunCreate -> run
    GET  /runs, /runs/{id}            state, spec, usage, gate info
    GET  /runs/{id}/events?after=N    progress feed
    GET  /runs/{id}/leaderboard       experiments table
    GET  /runs/{id}/labeling          Gate 1 labeling tasks
    POST /runs/{id}/gate1             Gate1Submission
    GET  /runs/{id}/gate2             winner vs baseline + failure cases
    POST /runs/{id}/gate2             {"approve": bool, "experiment_id"?, "note"?}
    POST /runs/{id}/stop
    GET  /runs/{id}/report            run_report.md
    GET  /runs/{id}/export            zip of the exported pipeline
    GET  /runs/{id}/media?path=       media files for the labeling UI (run data only)
    GET  /auth/status                 which Claude credential the server uses, and the ChatGPT sign-in
    POST /auth/chatgpt/start          begin "Continue with ChatGPT": returns the URL to open (same machine only)
    POST /auth/chatgpt/cancel         abandon a sign-in in progress
    POST /auth/chatgpt/logout         revoke and forget the ChatGPT sign-in

  Agentic runs (research_mode=agentic): steer the Researcher / Engineer agents
    GET  /runs/{id}/agents                       sessions: candidate, status, spend, submissions, best dev score
    GET  /runs/{id}/agents/{agent}/messages      conversation with one agent (its notes, questions, your messages)
    POST /runs/{id}/agents/{agent}/message       {"text"}: queued, delivered to the live session
    POST /runs/{id}/agents/{agent}/interrupt     stop what it is doing now (it keeps the session)
    POST /runs/{id}/agents/{agent}/budget        {"budget_usd"}: raise the session's hard spend limit
    GET  /runs/{id}/questions?status=open        questions agents asked (inbox)
    POST /runs/{id}/questions/{qid}/answer       {"answer"}
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel, Field

from autopipe.agents.eval_builder.schemas import Gate1Submission
from autopipe.agents.eval_builder.tools import labeling_tasks
from autopipe.agents.experiment_agent.tools import leaderboard
from autopipe.contracts import RunCreate, RunState
from autopipe.orchestrator.engine import GateError, Orchestrator
from autopipe.registry import autopipe_home
from autopipe.storage.db import new_id


class TextBody(BaseModel):
    text: str = Field(min_length=1, max_length=20000)


class AnswerBody(BaseModel):
    answer: str = Field(min_length=1, max_length=20000)


class BudgetBody(BaseModel):
    budget_usd: float = Field(gt=0, le=10000)


def _public_agent(a: dict[str, Any], open_q: int = 0) -> dict[str, Any]:
    return {k: a.get(k) for k in ("id", "candidate_id", "kind", "platform", "session_id", "status", "budget_usd",
                                  "cost_usd", "submissions", "best_dev", "trace_url", "last_message",
                                  "created_at", "updated_at")} | {
        "open_questions": open_q,
        # plan-billed platforms (ChatGPT) meter model calls instead of dollars
        "model_calls": (a.get("data_json") or {}).get("model_calls"),
        "max_calls": (a.get("data_json") or {}).get("max_calls")}


def _public_message(m: dict[str, Any]) -> dict[str, Any]:
    return {"id": m["id"], "agent_id": m["agent_id"], "direction": m["direction"], "kind": m["kind"],
            "text": m["text"], "answer": m["answer"], "status": m["status"], "data": m["data_json"],
            "ts": m["ts"], "answered_at": m["answered_at"]}


class Gate2Body(BaseModel):
    approve: bool
    experiment_id: str | None = None
    note: str = ""


def _public_run(o: Orchestrator, run: dict[str, Any]) -> dict[str, Any]:
    opts = run.get("options_json") or {}
    return {
        "id": run["id"], "state": run["state"], "description": run["description"], "task_id": run.get("task_id"),
        "gate_mode": run["gate_mode"], "data_dir": run["data_dir"], "eval_version": run.get("eval_version"),
        "spec": run.get("spec_json"), "profile": run.get("profile_json"), "usage": run.get("usage_json") or {},
        "winner_experiment_id": run.get("winner_experiment_id"), "error": run.get("error"),
        "spec_questions": opts.get("spec_questions", []), "spec_assumptions": opts.get("spec_assumptions", []),
        "candidates": opts.get("candidates", []), "rounds": opts.get("rounds", []),
        "eval_summary": opts.get("eval_summary"), "stop_reason": opts.get("stop_reason"),
        "has_export": bool(opts.get("export_dir")), "image": opts.get("image"),
        "research_mode": opts.get("research_mode", "catalog"), "split": opts.get("split"),
        "created_at": run.get("created_at"), "updated_at": run.get("updated_at"),
    }


def create_app(inline_worker: bool = False, orchestrator: Orchestrator | None = None) -> FastAPI:
    o = orchestrator or Orchestrator()
    app = FastAPI(title="AutoPipe platform API")
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
    uploads_root = autopipe_home() / "uploads"

    def get_run(run_id: str) -> dict[str, Any]:
        try:
            return o.db.get_run(run_id)
        except KeyError:
            raise HTTPException(404, f"run {run_id} not found") from None

    if inline_worker:
        stop = threading.Event()

        def loop() -> None:
            from autopipe.orchestrator.engine import WAITING

            worker = Orchestrator(o.db, platform=o.platform)
            while not stop.is_set():
                busy = False
                for r in worker.db.list_runs(limit=500):
                    st = RunState(r["state"])
                    if not st.terminal and st not in WAITING:
                        busy = True
                        worker.step(r["id"])
                if not busy:
                    stop.wait(0.5)

        @app.on_event("startup")
        def _start() -> None:
            threading.Thread(target=loop, name="autopipe-worker", daemon=True).start()

        @app.on_event("shutdown")
        def _stop() -> None:
            stop.set()

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True}

    @app.get("/auth/status")
    def auth() -> dict[str, Any]:
        """Which Claude credential this server uses (never the secret itself), and whether agentic runs work."""
        import os

        from autopipe.auth import SIGN_IN_COMMAND, auth_status
        from autopipe.chatgpt_auth import SIGN_IN_COMMAND as CHATGPT_SIGN_IN
        from autopipe.chatgpt_auth import default_auth

        st = auth_status()
        gpt = {**default_auth().status(), "sign_in_command": CHATGPT_SIGN_IN}
        offline = os.environ.get("AUTOPIPE_OFFLINE") == "1"
        demo = os.environ.get("AUTOPIPE_AGENT_PLATFORM") == "scripted-demo"
        providers = {"claude": demo or (st["signed_in"] and not offline),
                     "chatgpt": demo or (bool(gpt.get("plan_usage")) and not offline)}
        from autopipe.research.hermes_platform import hermes_status

        return {**st, "offline": offline, "scripted_demo_agents": demo,
                "agentic_available": any(providers.values()), "providers": providers,
                "sign_in_command": SIGN_IN_COMMAND, "chatgpt": gpt,
                "harnesses": {"managed": True, "loop": True, "hermes": hermes_status()}}

    def _local_only(request: Request) -> None:
        # the OAuth callback listens on this machine's loopback, and a sign-in changes whose plan agents use:
        # only someone at this machine may start or end one
        host = request.client.host if request.client else ""
        if host not in ("127.0.0.1", "::1", "localhost", "testclient"):
            raise HTTPException(403, "ChatGPT sign-in can only be started from the machine that runs AutoPipe "
                                     "(run `autopipe login --chatgpt` there)")

    @app.post("/auth/chatgpt/start")
    def chatgpt_start(request: Request) -> dict[str, Any]:
        from autopipe.chatgpt_auth import ChatGPTAuthError, default_auth

        _local_only(request)
        try:
            p = default_auth().start_sign_in()
        except ChatGPTAuthError as e:
            raise HTTPException(409, str(e)) from None
        return {"authorize_url": p.authorize_url, "redirect_uri": p.redirect_uri}

    @app.post("/auth/chatgpt/cancel")
    def chatgpt_cancel(request: Request) -> dict[str, Any]:
        from autopipe.chatgpt_auth import default_auth

        _local_only(request)
        default_auth().cancel()
        return {"ok": True}

    @app.post("/auth/chatgpt/logout")
    def chatgpt_logout(request: Request) -> dict[str, Any]:
        from autopipe.chatgpt_auth import default_auth

        _local_only(request)
        default_auth().sign_out()
        return {"ok": True}

    @app.post("/uploads")
    async def upload(files: list[UploadFile]) -> dict[str, Any]:
        d = uploads_root / new_id("up")
        d.mkdir(parents=True)
        names = []
        for f in files:
            if not f.filename:
                continue
            name = Path(f.filename).name  # never trust client paths
            if name == "reference.json":
                (d / "labels").mkdir(exist_ok=True)
                dst = d / "labels" / name
            else:
                (d / "data").mkdir(exist_ok=True)
                dst = d / "data" / name
            with dst.open("wb") as fh:
                shutil.copyfileobj(f.file, fh)
            names.append(name)
        return {"upload_id": d.name, "data_dir": str(d / "data"),
                "labels_dir": str(d / "labels") if (d / "labels").exists() else None, "files": names}

    @app.post("/runs")
    def create_run(req: RunCreate) -> dict[str, Any]:
        try:
            rid = o.create_run(req)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        return _public_run(o, o.db.get_run(rid))

    @app.get("/runs")
    def list_runs() -> list[dict[str, Any]]:
        return [{k: r.get(k) for k in ("id", "state", "description", "task_id", "created_at", "updated_at")}
                for r in o.db.list_runs()]

    @app.get("/runs/{run_id}")
    def run_detail(run_id: str) -> dict[str, Any]:
        return _public_run(o, get_run(run_id))

    @app.get("/runs/{run_id}/events")
    def events(run_id: str, after: int = 0) -> list[dict[str, Any]]:
        get_run(run_id)
        return [{"id": e["id"], "ts": e["ts"], "kind": e["kind"], "message": e["message"], "data": e["data_json"]}
                for e in o.db.events(run_id, after)]

    @app.get("/runs/{run_id}/leaderboard")
    def lb(run_id: str) -> list[dict[str, Any]]:
        run = get_run(run_id)
        exps = o.db.list_experiments(run_id)
        rows = leaderboard(exps)
        agentic = (run.get("options_json") or {}).get("research_mode") == "agentic"
        reveal = RunState(run["state"]) in (RunState.awaiting_gate2, RunState.packaging, RunState.completed)
        for r in rows:
            r["split"] = "test" if agentic else "eval"
        if agentic and not reveal:
            # while agents can still be steered, people see the same dev scores the agents see (decision 0015)
            dev = {e.id: (e.metrics_json or {}).get("dev") or {} for e in exps}
            for r in rows:
                d = dev.get(r["experiment_id"], {})
                r.update(split="dev", primary=d.get("primary"), precision=d.get("precision"), recall=d.get("recall"),
                         latency_per_minute_s=d.get("latency_per_minute_s"))
            rows.sort(key=lambda r: -(r["primary"] if isinstance(r["primary"], (int, float)) else -1))
        return rows

    @app.get("/runs/{run_id}/labeling")
    def labeling(run_id: str) -> dict[str, Any]:
        run = get_run(run_id)
        if RunState(run["state"]) != RunState.awaiting_gate1:
            return {"state": run["state"], "tasks": []}
        return {"state": run["state"], "spec": run.get("spec_json"),
                "questions": (run.get("options_json") or {}).get("spec_questions", []),
                "tasks": [t.model_dump() for t in labeling_tasks(o.load_draft(run_id), run_id)]}

    @app.post("/runs/{run_id}/gate1")
    def gate1(run_id: str, sub: Gate1Submission) -> dict[str, Any]:
        get_run(run_id)
        try:
            summary = o.submit_gate1(run_id, sub)
        except GateError as e:
            raise HTTPException(409, str(e)) from None
        except (KeyError, ValueError) as e:  # unknown item_id, "fix" without labels, bad spec override
            raise HTTPException(422, str(e)) from None
        return {"summary": summary.model_dump(), "run": _public_run(o, o.db.get_run(run_id))}

    @app.get("/runs/{run_id}/gate2")
    def gate2_info(run_id: str) -> dict[str, Any]:
        get_run(run_id)
        return o.gate2_payload(run_id)

    @app.post("/runs/{run_id}/gate2")
    def gate2(run_id: str, body: Gate2Body) -> dict[str, Any]:
        get_run(run_id)
        try:
            o.submit_gate2(run_id, body.approve, body.experiment_id, body.note)
        except GateError as e:
            raise HTTPException(409, str(e)) from None
        return _public_run(o, o.db.get_run(run_id))

    @app.post("/runs/{run_id}/stop")
    def stop_run(run_id: str) -> dict[str, Any]:
        get_run(run_id)
        o.stop(run_id)
        return _public_run(o, o.db.get_run(run_id))

    @app.get("/runs/{run_id}/report", response_class=PlainTextResponse)
    def report(run_id: str) -> str:
        get_run(run_id)
        p = o.run_dir(run_id) / "run_report.md"
        if not p.exists():
            raise HTTPException(404, "no report yet")
        return p.read_text()

    @app.get("/runs/{run_id}/report/clips/{name}")
    def report_clip(run_id: str, name: str) -> FileResponse:
        get_run(run_id)
        p = o.run_dir(run_id) / "clips" / Path(name).name
        if not p.exists():
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/runs/{run_id}/export")
    def export(run_id: str) -> FileResponse:
        run = get_run(run_id)
        d = (run.get("options_json") or {}).get("export_dir")
        if not d or not Path(d).exists():
            raise HTTPException(404, "nothing exported for this run")
        z = o.run_dir(run_id) / f"{run_id}_export.zip"  # cached next to the export; rebuilt if missing
        if not z.exists():
            shutil.make_archive(str(z.with_suffix("")), "zip", d)
        return FileResponse(z, filename=z.name, media_type="application/zip")

    @app.get("/runs/{run_id}/media")
    def media(run_id: str, path: str) -> FileResponse:
        run = get_run(run_id)
        p = Path(path).resolve()
        allowed = [Path(run["data_dir"]).resolve(), o.run_dir(run_id).resolve()]
        if not any(p.is_relative_to(a) for a in allowed) or not p.is_file():
            raise HTTPException(403, "path is outside this run's data")
        return FileResponse(p)

    # ------------------------------------------------------------------ agents (human <-> agent channel)
    def get_agent(run_id: str, agent_id: str) -> dict[str, Any]:
        get_run(run_id)
        try:
            a = o.db.get_agent(agent_id)
        except KeyError:
            raise HTTPException(404, f"agent {agent_id} not found") from None
        if a["run_id"] != run_id:
            raise HTTPException(404, f"agent {agent_id} not found")
        return a

    def require_active(run_id: str, a: dict[str, Any]) -> None:
        st = RunState(get_run(run_id)["state"])
        if st not in (RunState.researching, RunState.experimenting):
            raise HTTPException(409, f"the run is {st.value}; agents only take input while it is researching or "
                                     "experimenting")
        if a["status"] in ("failed", "stopped"):
            raise HTTPException(409, f"agent is {a['status']}")

    @app.get("/runs/{run_id}/agents")
    def agents(run_id: str) -> list[dict[str, Any]]:
        get_run(run_id)
        open_q: dict[str, int] = {}
        for m in o.db.agent_messages(run_id, direction="from_agent", status="open"):
            open_q[m["agent_id"]] = open_q.get(m["agent_id"], 0) + 1
        return [_public_agent(a, open_q.get(a["id"], 0)) for a in o.db.list_agents(run_id)]

    @app.get("/runs/{run_id}/agents/{agent_id}/messages")
    def agent_messages(run_id: str, agent_id: str) -> list[dict[str, Any]]:
        get_agent(run_id, agent_id)
        return [_public_message(m) for m in o.db.agent_messages(run_id, agent_id=agent_id)]

    @app.get("/runs/{run_id}/agents/{agent_id}/submissions")
    def agent_submissions(run_id: str, agent_id: str) -> list[dict[str, Any]]:
        """The agent's submissions with what the agent saw (dev split). Hidden test metrics are only shown once
        the run reaches Gate 2."""
        get_agent(run_id, agent_id)
        st = RunState(get_run(run_id)["state"])
        reveal = st in (RunState.awaiting_gate2, RunState.packaging, RunState.completed)
        out = []
        for e in o.db.list_experiments(run_id):
            cfg = e.config_json or {}
            if cfg.get("agent_id") != agent_id:
                continue
            m = e.metrics_json or {}
            out.append({
                "experiment_id": e.id, "submission": cfg.get("submission"), "status": e.status.value,
                "hypothesis": cfg.get("hypothesis", ""), "notes": e.notes, "code_hash": e.code_hash,
                "started_at": e.started_at, "finished_at": e.finished_at, "gpu_seconds": e.gpu_seconds,
                "dev": m.get("dev"), "dev_constraint_violations": m.get("dev_constraint_violations", []),
                "test_primary": m.get("primary") if reveal else None, "test_revealed": reveal,
            })
        return out

    @app.post("/runs/{run_id}/agents/{agent_id}/message")
    def agent_message(run_id: str, agent_id: str, body: TextBody) -> dict[str, Any]:
        a = get_agent(run_id, agent_id)
        require_active(run_id, a)
        mid = o.db.add_agent_message(run_id, agent_id, "to_agent", "message", body.text)
        o.db.log(run_id, "steer", f"message to {a['candidate_id'] or a['kind']}: {body.text[:200]}",
                 {"agent_id": agent_id, "message_id": mid})
        return _public_message(o.db.get_agent_message(mid))

    @app.post("/runs/{run_id}/agents/{agent_id}/interrupt")
    def agent_interrupt(run_id: str, agent_id: str) -> dict[str, Any]:
        a = get_agent(run_id, agent_id)
        require_active(run_id, a)
        mid = o.db.add_agent_message(run_id, agent_id, "to_agent", "interrupt", "interrupt")
        o.db.log(run_id, "steer", f"interrupt {a['candidate_id'] or a['kind']}", {"agent_id": agent_id})
        return _public_message(o.db.get_agent_message(mid))

    def _answer_budget_questions(run_id: str, agent_id: str, answer: str) -> None:
        from datetime import UTC, datetime

        for q in o.db.agent_messages(run_id, agent_id=agent_id, direction="from_agent", status="open"):
            if (q["data_json"] or {}).get("type") == "budget":
                o.db.update_agent_message(q["id"], status="answered", answer=answer, answered_at=datetime.now(UTC))

    @app.post("/runs/{run_id}/agents/{agent_id}/budget")
    def agent_budget(run_id: str, agent_id: str, body: BudgetBody) -> dict[str, Any]:
        a = get_agent(run_id, agent_id)
        require_active(run_id, a)
        if str(a["platform"]).endswith("chatgpt"):  # plan usage has no price: a raise grants another block of model calls
            mid = o.db.add_agent_message(run_id, agent_id, "to_agent", "budget", "more model calls",
                                         {"budget_usd": float(a["budget_usd"] or 0), "calls": True})
            _answer_budget_questions(run_id, agent_id, "Granted another block of model calls")
            o.db.log(run_id, "steer", f"more model calls for {a['candidate_id'] or a['kind']}", {"agent_id": agent_id})
            return _public_message(o.db.get_agent_message(mid))
        if body.budget_usd <= float(a["cost_usd"] or 0):
            raise HTTPException(422, f"the new budget must exceed what the agent has spent (${a['cost_usd']})")
        run = get_run(run_id)
        spec_budget = ((run.get("spec_json") or {}).get("budget") or {}).get("api_usd")
        others = sum(float(x["budget_usd"] or 0) for x in o.db.list_agents(run_id) if x["id"] != agent_id
                     and x["status"] not in ("finished", "failed", "stopped"))
        spent_done = sum(float(x["cost_usd"] or 0) for x in o.db.list_agents(run_id)
                         if x["status"] in ("finished", "failed", "stopped"))
        if spec_budget is not None and body.budget_usd + others + spent_done > float(spec_budget) + 1e-9:
            raise HTTPException(422, f"this would exceed the run's API budget (${spec_budget}); raise the run "
                                     "budget first")
        mid = o.db.add_agent_message(run_id, agent_id, "to_agent", "budget", f"budget -> ${body.budget_usd:.2f}",
                                     {"budget_usd": body.budget_usd})
        _answer_budget_questions(run_id, agent_id, f"Budget raised to ${body.budget_usd:.2f}")
        o.db.log(run_id, "steer", f"budget of {a['candidate_id'] or a['kind']} -> ${body.budget_usd:.2f}",
                 {"agent_id": agent_id})
        return _public_message(o.db.get_agent_message(mid))

    @app.get("/runs/{run_id}/questions")
    def questions(run_id: str, status: str | None = None) -> list[dict[str, Any]]:
        get_run(run_id)
        agents_by_id = {a["id"]: a for a in o.db.list_agents(run_id)}
        out = []
        for m in o.db.agent_messages(run_id, direction="from_agent", status=status):
            if m["kind"] != "question":
                continue
            a = agents_by_id.get(m["agent_id"], {})
            out.append(_public_message(m) | {"candidate_id": a.get("candidate_id"), "agent_kind": a.get("kind")})
        return out

    @app.post("/runs/{run_id}/questions/{qid}/answer")
    def answer(run_id: str, qid: int, body: AnswerBody) -> dict[str, Any]:
        get_run(run_id)
        try:
            m = o.db.get_agent_message(qid)
        except KeyError:
            raise HTTPException(404, "question not found") from None
        if m["run_id"] != run_id or m["kind"] != "question":
            raise HTTPException(404, "question not found")
        if m["status"] != "open":
            raise HTTPException(409, f"question is {m['status']}")
        if (m["data_json"] or {}).get("type") == "budget":
            raise HTTPException(409, "this is a budget request: raise the agent's budget instead")
        from datetime import UTC, datetime

        o.db.update_agent_message(qid, status="answered", answer=body.answer, answered_at=datetime.now(UTC))
        o.db.log(run_id, "steer", f"answered: {body.answer[:200]}", {"message_id": qid})
        return _public_message(o.db.get_agent_message(qid))

    return app
