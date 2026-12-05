"""Core promise: export only if the winner beats the baseline (decision 0010)."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from autopipe.contracts import ExperimentRecord, ExperimentStatus, RunState, TaskSpec
from autopipe.orchestrator.engine import GateError, Orchestrator

from .conftest import EXAMPLES

SPEC = TaskSpec.from_yaml(EXAMPLES / "forklift_proximity" / "task_spec.yaml").model_dump(mode="json", by_alias=True)


def _run(o: Orchestrator, tmp_path, scores: dict[str, float]) -> tuple[str, dict[str, str]]:
    rid = o.db.create_run(description="d", data_dir=str(tmp_path), gate_mode="human", spec_json=SPEC,
                          profile_json={"n_files": 1, "modalities": {"video": 1}, "total_duration_s": 1, "files": []},
                          options_json={"candidates": [{"id": "base", "family": "baseline"}, {"id": "new", "family": "x"}]},
                          eval_version="tsk_rules/eval_v1")
    ids = {}
    for i, (cid, sc) in enumerate(scores.items()):
        e = ExperimentRecord(id=f"exp_{cid}", run_id=rid, candidate_id=cid, config_json={"kind": "experiment"},
                             code_hash="c", data_version="d", eval_version="e", seed=0,
                             status=ExperimentStatus.succeeded, metrics_json={"primary": sc},
                             started_at=datetime(2026, 1, 1, 0, i, tzinfo=UTC), notes="Hypothesis: h")
        o.db.insert_experiment(e)
        ids[cid] = e.id
    o.db.set_state(rid, RunState.awaiting_gate2)
    return rid, ids


def test_winner_beating_baseline_goes_to_packaging(tmp_path):
    o = Orchestrator()
    rid, _ = _run(o, tmp_path, {"base": 0.5, "new": 0.8})
    o.submit_gate2(rid, approve=True)
    assert o.db.get_run(rid)["state"] == "packaging"


def test_no_export_when_nothing_beats_baseline(tmp_path):
    o = Orchestrator()
    rid, _ = _run(o, tmp_path, {"base": 0.8, "new": 0.6})
    o.submit_gate2(rid, approve=True)
    run = o.db.get_run(rid)
    assert run["state"] == "completed"
    assert "nothing exported" in o.db.events(rid)[-1]["message"]


def test_explicit_human_override_exports(tmp_path):
    o = Orchestrator()
    rid, ids = _run(o, tmp_path, {"base": 0.8, "new": 0.6})
    o.submit_gate2(rid, approve=True, experiment_id=ids["new"])
    assert o.db.get_run(rid)["state"] == "packaging"
    assert o.db.get_run(rid)["options_json"]["gate2"]["override"] is True


def test_auto_mode_never_overrides(tmp_path):
    o = Orchestrator()
    rid, ids = _run(o, tmp_path, {"base": 0.8, "new": 0.6})
    o.submit_gate2(rid, approve=True, experiment_id=ids["new"], auto=True)
    assert o.db.get_run(rid)["state"] == "completed"


def test_reject_stops_and_wrong_state_refused(tmp_path):
    o = Orchestrator()
    rid, _ = _run(o, tmp_path, {"base": 0.5, "new": 0.8})
    o.submit_gate2(rid, approve=False, note="not convinced")
    assert o.db.get_run(rid)["state"] == "stopped"
    with pytest.raises(GateError):
        o.submit_gate2(rid, approve=True)
