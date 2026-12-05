"""M4 + M6: full unattended forklift run (offline agents, simulated Gate 1 reviewer).

M4: leaderboard has >= 3 entries including a baseline; the run completes with an export.
M6: the fine-tuned detector beats the zero-shot detector (or the report explains why).
"""

from __future__ import annotations

import json

import pytest
import yaml

from autopipe.agents.experiment_agent.tools import leaderboard
from autopipe.contracts import ExperimentStatus, RunCreate, RunState
from autopipe.orchestrator.engine import Orchestrator

from .conftest import EXAMPLES


def _auto_run(ex: str, **opts) -> tuple[Orchestrator, str]:
    d = EXAMPLES / ex
    spec = yaml.safe_load((d / "task_spec.yaml").read_text())
    o = Orchestrator()
    rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(d / "data"), task_spec=spec,
                                 gate_mode="auto", labels_dir=str(d / "labels"), parallelism=4))
    o._set_opts(rid, build_wheel=False, **opts)
    o.drive(rid)
    return o, rid


@pytest.mark.slow
def test_forklift_unattended_run():
    o, rid = _auto_run("forklift_proximity")
    run = o.db.get_run(rid)
    assert run["state"] == RunState.completed.value, run.get("error")
    exps = o.db.list_experiments(rid)
    lb = [r for r in leaderboard(exps) if r["status"] == "succeeded" and r["primary"] is not None]
    cands = {c["id"]: c for c in run["options_json"]["candidates"]}
    assert len(lb) >= 3
    assert any(cands[r["candidate_id"]]["family"] == "baseline" for r in lb)
    # every experiment records what is needed to reproduce it
    for e in exps:
        assert e.code_hash and e.data_version and e.eval_version and e.seed is not None
        assert e.notes.startswith("Hypothesis:")
        assert e.status in (ExperimentStatus.succeeded, ExperimentStatus.failed)

    # M6: fine-tuned student vs zero-shot detector composition
    best = {}
    for r in lb:
        best[r["candidate_id"]] = max(best.get(r["candidate_id"], 0.0), r["primary"])
    report = (o.run_dir(rid) / "run_report.md").read_text()
    assert best["cand_finetune_detector"] > best["cand_det_track_geom"] or "fine-tun" in report.lower()

    winner = o.db.get_experiment(run["winner_experiment_id"])
    assert winner.metrics_json["primary"] >= yaml.safe_load(
        (EXAMPLES / "forklift_proximity" / "task_spec.yaml").read_text())["metric"]["min_acceptable"]
    assert not winner.metrics_json.get("constraint_violations")

    export = o.run_dir(rid) / "export"
    prov = json.loads((export / "manifest.json").read_text())
    assert prov["experiment_id"] == winner.id and prov["eval_version"] == winner.eval_version
    assert (export / "expected" / "outputs.json").exists()
    assert "auto-approved" in report and "## Failure cases" in report and "## How to reproduce" in report


@pytest.mark.slow
@pytest.mark.parametrize("ex", ["robot_grasp_outcome", "natural_language_clip_search", "meeting_action_items"])
def test_other_examples_complete(ex):
    o, rid = _auto_run(ex)
    run = o.db.get_run(rid)
    assert run["state"] == RunState.completed.value, (run.get("error"), [e["message"] for e in o.db.events(rid)][-8:])
    assert len([e for e in o.db.list_experiments(rid) if e.status == ExperimentStatus.succeeded]) >= 3
