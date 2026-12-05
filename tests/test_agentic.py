"""Agentic research mode, driven by ScriptedPlatform (deterministic stand-ins for Claude sessions).

The scripts write real candidate code and call the same custom tools a Managed Agents session would, so the
scoring jobs, hidden test split, experiment log, budgets, human steering and code export all run for real. What
is NOT exercised here is the Managed Agents API itself (no credentials in CI).
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi.testclient import TestClient

from autopipe.agents.eval_builder.schemas import Gate1Submission
from autopipe.agents.eval_builder.tools import SimulatedReviewer
from autopipe.api.app import create_app
from autopipe.contracts import ExperimentStatus, RunCreate, RunState
from autopipe.orchestrator.engine import Orchestrator
from autopipe.research.agentic import AUTO_ANSWER, ResearchSubmission
from autopipe.research.contract import split_eval_set
from autopipe.research.platform import Call, Cost, Say, ScriptCtx, ScriptedPlatform, safe_extract

from .conftest import EXAMPLES

FORKLIFT = EXAMPLES / "forklift_proximity"

EMPTY_PREDICT = "def predict(input_path, inputs):\n    return {'events': []}\n"
BROKEN_PREDICT = "import torch_that_does_not_exist\n\ndef predict(input_path, inputs):\n    return {}\n"
REFERENCE_PREDICT = '''from pathlib import Path

from autopipe.contracts import PipelineManifest
from autopipe.evals.harness import result_to_prediction
from autopipe.pipelines.runtime import run_pipeline

M = PipelineManifest.from_yaml(Path(__file__).parent / "pipeline.yaml")


def predict(input_path, inputs):
    return result_to_prediction("temporal_events", run_pipeline(M, input_path, extra_inputs=inputs))
'''


def research_submission(ids: dict[str, str]) -> dict[str, Any]:
    return {"notes_md": "Scripted research notes: three approaches of increasing complexity.",
            "candidates": [{"id": cid, "family": fam, "title": f"approach {cid}",
                            "approach": f"Scripted approach for {cid}, using concrete models and libraries.",
                            "hypothesis": "Should beat the baseline on the near-miss slice.",
                            "references": ["https://example.org/paper"]} for cid, fam in ids.items()]}


def make_researcher(seen: dict[str, list[Any]], ids: dict[str, str]):
    def researcher(ctx: ScriptCtx):
        labels = json.loads((ctx.data_root / "dev_labels.json").read_text())
        seen["dev_labels"].append(labels)
        seen["researcher_files"].append(sorted(p.name for p in (ctx.data_root / "dev").iterdir()))
        yield Say("Looking at the data and searching for approaches.")
        yield Cost(0.5)
        r = yield Call("submit_research", {"notes_md": "too short", "candidates": []})
        seen["research_error"].append(r)
        r = yield Call("submit_research", research_submission(ids))
        seen["research_ok"].append(r)
    return researcher


def write_candidate(ws: Path, predict: str, with_pipeline: bool = False) -> None:
    d = ws / "candidate"
    d.mkdir(exist_ok=True)
    (d / "predict.py").write_text(predict)
    (d / "NOTES.md").write_text("Scripted engineer notes.\n")
    if with_pipeline:
        shutil.copy(FORKLIFT / "pipeline.yaml", d / "pipeline.yaml")


# --------------------------------------------------------------------------------------------- unit level
def test_research_submission_requires_one_baseline():
    ok = research_submission({"cand_a": "baseline", "cand_b": "composition", "cand_c": "finetune"})
    assert len(ResearchSubmission.model_validate(ok).to_candidates()) == 3
    bad = research_submission({"cand_a": "composition", "cand_b": "composition", "cand_c": "finetune"})
    with pytest.raises(ValueError, match="baseline"):
        ResearchSubmission.model_validate(bad)


def test_safe_extract_rejects_escaping_paths(tmp_path):
    import io
    import tarfile

    arc = tmp_path / "evil.tar.gz"
    with tarfile.open(arc, "w:gz") as tf:
        data = b"x"
        info = tarfile.TarInfo("../escape.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    with pytest.raises(ValueError, match="unsafe"):
        safe_extract(arc, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_scripted_platform_budget_and_interrupt(tmp_path):
    from autopipe.research.agentic import engineer_definition

    log: list[str] = []

    def script(ctx: ScriptCtx):
        yield Cost(3)
        r = yield Call("finish", {"summary": "x"})
        log.append(r)

    p = ScriptedPlatform({"engineer": script})
    h = p.create_session(engineer_definition(), title="t", message=lambda h: "go", budget_usd=2, inputs={},
                         metadata={}, local_workspace=tmp_path)
    evs = list(p.events(h.id))
    assert evs[-1].stop_reason == "budget_reached"
    p.set_budget(h.id, 10)
    evs = p.events(h.id)
    ev = next(e for e in evs if e.type == "custom_tool_use")
    p.send_tool_result(h.id, ev.id, "ok")
    rest = list(evs)
    assert rest[-1].stop_reason == "end_turn" and log == ["ok"]


# --------------------------------------------------------------------------------------------- run level
def _gate1(o: Orchestrator, rid: str) -> None:
    run = o.db.get_run(rid)
    refs = o._labels(run) or {}
    o.submit_gate1(rid, Gate1Submission(decisions=SimulatedReviewer(refs).review(o.load_draft(rid))))


def _create(o: Orchestrator, gate_mode: str, **opts: Any) -> str:
    spec = yaml.safe_load((FORKLIFT / "task_spec.yaml").read_text())
    rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(FORKLIFT / "data"), task_spec=spec,
                                 gate_mode=gate_mode, labels_dir=str(FORKLIFT / "labels"), research_mode="agentic",
                                 max_submissions=3, **opts))
    o._set_opts(rid, build_wheel=False)
    return rid


def _wait(cond, timeout: float = 120, what: str = "") -> Any:
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(0.2)
    raise AssertionError(f"timed out waiting for {what}")


def test_agentic_mode_needs_credentials():
    o = Orchestrator()  # tests run with AUTOPIPE_OFFLINE=1 and no platform injected
    with pytest.raises(ValueError, match="credentials"):
        _create(o, "auto")


def test_agentic_run_with_human_steering():
    """Human mode: an agent question is answered through the API, a message reaches the agent mid-run, a
    budget-paused agent resumes after a raise, and Gate 2 exports the chosen code candidate."""
    seen: dict[str, list[Any]] = defaultdict(list)
    ids = {"cand_base": "baseline", "cand_steer": "composition", "cand_idle": "finetune"}

    def engineer(ctx: ScriptCtx):
        cand = ctx.metadata["candidate"]
        seen["first_message"].append(ctx.message)
        if cand == "cand_idle":
            yield Call("finish", {"summary": "nothing to try"})
            return
        write_candidate(ctx.workspace, EMPTY_PREDICT)
        fb = json.loads((yield Call("submit_candidate", {"path": "candidate", "hypothesis": "empty predictor"})))
        seen[f"feedback_{cand}"].append(fb)
        if cand == "cand_steer":
            seen["answer"].append((yield Call("ask_human", {"question": "Does a reach truck count as a forklift?"})))
            t0 = time.time()
            while not ctx.inbox and time.time() - t0 < 60:
                time.sleep(0.1)
            seen["inbox"].append(list(ctx.inbox))
            yield Cost(12)  # exceeds the $10 session budget -> paused until a human raises it
            seen["resumed"].append(True)
        yield Call("finish", {"summary": f"{cand} done"})

    platform = ScriptedPlatform({"researcher": make_researcher(seen, ids), "engineer": engineer})
    o = Orchestrator(platform=platform)
    rid = _create(o, "human", agent_budget_usd=10)
    assert o.drive(rid) == RunState.awaiting_gate1
    _gate1(o, rid)
    api = TestClient(create_app(orchestrator=o))
    # steering is refused outside the research / experiment phases
    t = threading.Thread(target=o.drive, args=(rid,), daemon=True)
    t.start()

    q = _wait(lambda: api.get(f"/runs/{rid}/questions", params={"status": "open"}).json(), what="a question")
    assert "reach truck" in q[0]["text"] and q[0]["candidate_id"] == "cand_steer"
    agents = {a["candidate_id"]: a for a in api.get(f"/runs/{rid}/agents").json()}
    steer = agents["cand_steer"]
    assert steer["status"] == "waiting_human" and steer["open_questions"] == 1
    assert api.post(f"/runs/{rid}/questions/{q[0]['id']}/answer", json={"answer": "Yes, count it."}).status_code == 200
    assert api.post(f"/runs/{rid}/questions/{q[0]['id']}/answer", json={"answer": "again"}).status_code == 409
    r = api.post(f"/runs/{rid}/agents/{steer['id']}/message", json={"text": "Focus on near misses."})
    assert r.status_code == 200
    _wait(lambda: api.get(f"/runs/{rid}/agents").json() and any(
        a["status"] == "budget_paused" for a in api.get(f"/runs/{rid}/agents").json()), what="budget pause")
    assert api.post(f"/runs/{rid}/agents/{steer['id']}/budget", json={"budget_usd": 5}).status_code == 422
    assert api.post(f"/runs/{rid}/agents/{steer['id']}/budget", json={"budget_usd": 1000}).status_code == 422
    bq = [q for q in api.get(f"/runs/{rid}/questions", params={"status": "open"}).json()
          if (q["data"] or {}).get("type") == "budget"]
    assert len(bq) == 1 and api.post(f"/runs/{rid}/questions/{bq[0]['id']}/answer",
                                     json={"answer": "x"}).status_code == 409
    lb = api.get(f"/runs/{rid}/leaderboard").json()
    assert lb and {r["split"] for r in lb} == {"dev"}  # no hidden test scores while agents can be steered
    subs = api.get(f"/runs/{rid}/agents/{steer['id']}/submissions").json()
    assert subs[0]["dev"]["primary"] is not None and subs[0]["test_primary"] is None
    assert api.post(f"/runs/{rid}/agents/{steer['id']}/budget", json={"budget_usd": 25}).status_code == 200
    assert not [q for q in api.get(f"/runs/{rid}/questions", params={"status": "open"}).json()
                if (q["data"] or {}).get("type") == "budget"]
    t.join(timeout=180)
    assert not t.is_alive()

    run = o.db.get_run(rid)
    assert run["state"] == RunState.awaiting_gate2.value, run.get("error")
    assert seen["answer"] == ["The user answered: Yes, count it."]
    assert seen["inbox"] == [["Message from the user: Focus on near misses."]]
    assert seen["resumed"] == [True]
    # agents never see hidden test results; their first message names the contract and the data
    fb = seen["feedback_cand_steer"][0]
    assert "dev_metrics" in fb and not any("test" in k for k in fb)
    assert "predict(input_path: str, inputs: dict)" in seen["first_message"][0]
    # dev labels given to agents never include hidden test items
    dev, test = split_eval_set(o.evals.load(run["options_json"]["eval_ref"]["task_id"],
                                            run["options_json"]["eval_ref"]["version"]))
    assert {x["item_id"] for x in seen["dev_labels"][0]} == {i.item_id for i in dev.items}
    assert not {i.item_id for i in dev.items} & {i.item_id for i in test.items}
    agents = {a["candidate_id"]: a for a in api.get(f"/runs/{rid}/agents").json()}
    assert agents["cand_steer"]["status"] == "finished" and agents["cand_steer"]["cost_usd"] == 12
    assert agents[""]["kind"] == "researcher"
    msgs = api.get(f"/runs/{rid}/agents/{steer['id']}/messages").json()
    assert [m["kind"] for m in msgs if m["direction"] == "to_agent"] == ["message", "budget"]
    assert all(m["status"] == "delivered" for m in msgs if m["direction"] == "to_agent")
    assert {r["split"] for r in api.get(f"/runs/{rid}/leaderboard").json()} == {"test"}
    assert api.get(f"/runs/{rid}/agents/{steer['id']}/submissions").json()[0]["test_revealed"] is True
    exps = o.db.list_experiments(rid)
    assert len(exps) == 2 and all(e.status == ExperimentStatus.succeeded for e in exps)
    assert all(e.config_json["kind"] == "code" and "dev" in e.metrics_json for e in exps)
    # both empty predictors tie with the baseline, so only an explicit human choice exports one (decision 0010)
    steer_exp = next(e for e in exps if e.candidate_id == "cand_steer")
    assert api.post(f"/runs/{rid}/agents/{steer['id']}/message", json={"text": "late"}).status_code == 409
    r = api.post(f"/runs/{rid}/gate2", json={"approve": True, "experiment_id": steer_exp.id})
    assert r.status_code == 200
    assert o.drive(rid) == RunState.completed
    export = Path(o.db.get_run(rid)["options_json"]["export_dir"])
    assert (export / "candidate" / "predict.py").read_text() == EMPTY_PREDICT
    assert json.loads((export / "manifest.json").read_text())["experiment_id"] == steer_exp.id
    video = sorted((FORKLIFT / "data").glob("*.mp4"))[0]
    out = subprocess.run([sys.executable, str(export / "serve.py"), "batch", str(video)], capture_output=True,
                         text=True, check=True)
    assert json.loads(out.stdout.splitlines()[0])["output"] == {"events": []}


@pytest.mark.slow
def test_agentic_unattended_run_exports_the_best_code():
    """Auto mode: three engineers (working reference pipeline, empty baseline, broken import); the working one
    wins on the hidden test split and is exported; questions are auto-answered; a budget stop ends one agent."""
    seen: dict[str, list[Any]] = defaultdict(list)
    ids = {"cand_base": "baseline", "cand_reference": "composition", "cand_broken": "finetune"}

    def engineer(ctx: ScriptCtx):
        cand = ctx.metadata["candidate"]
        if cand == "cand_base":
            write_candidate(ctx.workspace, EMPTY_PREDICT)
        elif cand == "cand_broken":
            write_candidate(ctx.workspace, BROKEN_PREDICT)
        else:
            write_candidate(ctx.workspace, REFERENCE_PREDICT, with_pipeline=True)
        fb = json.loads((yield Call("submit_candidate", {"path": "candidate", "hypothesis": f"{cand} v1"})))
        seen[cand].append(fb)
        if cand == "cand_broken":
            yield Cost(20)  # blows the ~$14.8 session budget; auto mode does not raise it
            seen["broken_continued"].append(True)
        if cand == "cand_reference":
            seen["auto_answer"].append((yield Call("ask_human", {"question": "Which threshold?"})))
            bad = yield Call("submit_candidate", {"path": "../../..", "hypothesis": "escape"})
            seen["escape"].append(bad)
        yield Call("finish", {"summary": "done"})

    platform = ScriptedPlatform({"researcher": make_researcher(seen, ids), "engineer": engineer})
    o = Orchestrator(platform=platform)
    rid = _create(o, "auto")
    assert o.drive(rid) == RunState.completed, o.db.get_run(rid).get("error")
    run = o.db.get_run(rid)
    exps = {e.candidate_id: e for e in o.db.list_experiments(rid)}
    assert run["winner_experiment_id"] == exps["cand_reference"].id
    ref = exps["cand_reference"]
    assert ref.metrics_json["primary"] > 0.6 and ref.metrics_json["dev"]["primary"] > 0.6
    assert exps["cand_base"].metrics_json["primary"] == 0.0
    assert exps["cand_broken"].status == ExperimentStatus.failed and "torch_that_does_not_exist" in exps[
        "cand_broken"].notes
    assert seen["cand_broken"][0]["import_error"] and not seen["broken_continued"]
    assert seen["auto_answer"] == [AUTO_ANSWER]
    assert seen["escape"][0].startswith("error") and "inside your working directory" in seen["escape"][0]
    assert all("test" not in k for fb in seen["cand_reference"] for k in fb)
    usage = run["usage_json"]
    assert usage["api_usd"] >= 0.5 and usage["gpu_seconds"] > 0
    export = Path(run["options_json"]["export_dir"])
    video = sorted((FORKLIFT / "data").glob("*.mp4"))[0]
    out = subprocess.run([sys.executable, str(export / "serve.py"), "batch", str(video)], capture_output=True,
                         text=True, check=True, cwd=export)
    assert "events" in json.loads(out.stdout.splitlines()[0])["output"]
    report = (o.run_dir(rid) / "run_report.md").read_text()
    assert "cand_reference" in report


def test_scripted_demo_platform_runs_unattended(monkeypatch):
    """The opt-in demo agents (AUTOPIPE_AGENT_PLATFORM=scripted-demo) used by the browser test and UI work."""
    monkeypatch.setenv("AUTOPIPE_AGENT_PLATFORM", "scripted-demo")
    monkeypatch.setenv("AUTOPIPE_DEMO_WAIT_S", "0")
    d = EXAMPLES / "shelf_gap_detection"
    spec = yaml.safe_load((d / "task_spec.yaml").read_text())
    o = Orchestrator()
    rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(d / "data"), task_spec=spec, gate_mode="auto",
                                 labels_dir=str(d / "labels"), research_mode="agentic", agent_budget_usd=2))
    o._set_opts(rid, build_wheel=False)
    state = o.drive(rid)
    assert state in (RunState.completed, RunState.stopped), o.db.get_run(rid).get("error")
    agents = {a["candidate_id"]: a for a in o.db.list_agents(rid)}
    assert {a["platform"] for a in agents.values()} == {"scripted"}
    assert agents["cand_demo_steerable"]["status"] == "finished"  # paused at its budget, auto mode stops it
    qs = o.db.agent_messages(rid, direction="from_agent")
    assert any(q["kind"] == "question" and q["answer"] == AUTO_ANSWER for q in qs)
    assert not o.db.agent_messages(rid, direction="from_agent", status="open")
    exps = o.db.list_experiments(rid)
    assert {e.candidate_id for e in exps} == {"cand_demo_empty", "cand_demo_majority", "cand_demo_steerable"}
