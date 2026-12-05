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
"""

from __future__ import annotations

import shutil
import threading
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from autopipe.agents.eval_builder.schemas import Gate1Submission
from autopipe.agents.eval_builder.tools import labeling_tasks
from autopipe.agents.experiment_agent.tools import leaderboard
from autopipe.contracts import RunCreate, RunState
from autopipe.orchestrator.engine import GateError, Orchestrator
from autopipe.registry import autopipe_home
from autopipe.storage.db import new_id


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

            worker = Orchestrator(o.db)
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
        get_run(run_id)
        return leaderboard(o.db.list_experiments(run_id))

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

    return app
