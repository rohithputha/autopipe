"""M3: budgets are hard limits. Work that would exceed them is killed and the run ends as budget_exceeded."""

from __future__ import annotations

import time

import pytest
import yaml

from autopipe.contracts import Budget, BudgetUsage, ExperimentStatus, RunCreate, RunState
from autopipe.orchestrator.engine import Orchestrator
from autopipe.orchestrator.scheduler import BudgetExceeded, BudgetMeter, JobRequest, RunStopped, Scheduler
from autopipe.runner.backends import LocalProcessBackend
from autopipe.storage.db import DB

from .conftest import EXAMPLES


def _sched(tmp_path, budget: Budget, stop=lambda: False) -> tuple[Scheduler, DB, str]:
    db = DB()
    rid = db.create_run(description="budget test", data_dir=str(tmp_path), gate_mode="auto", options_json={})
    s = Scheduler(db, rid, LocalProcessBackend(), BudgetMeter(budget, BudgetUsage()), tmp_path / "jobs",
                  data_version="d", eval_version="e", parallelism=2, poll_s=0.2, stop_check=stop)
    return s, db, rid


def _sleep(i: int, seconds: float = 30, api: float = 0.0) -> JobRequest:
    return JobRequest(candidate_id=f"sleep{i}", kind="sleep", hypothesis="sleeping costs compute",
                      config={"seconds": seconds, "api_usd_per_tick": api})


def test_gpu_budget_kills_running_jobs(tmp_path):
    s, db, rid = _sched(tmp_path, Budget(gpu_hours=0.001, api_usd=10, wall_clock_hours=1))  # 3.6 gpu-seconds
    t0 = time.time()
    with pytest.raises(BudgetExceeded, match="gpu_hours"):
        s.run_batch([_sleep(0), _sleep(1)])
    assert time.time() - t0 < 15  # killed, not waited for
    exps = db.list_experiments(rid)
    assert len(exps) == 2 and all(e.status == ExperimentStatus.killed_budget for e in exps)
    assert all("budget exceeded" in e.notes for e in exps)


def test_api_budget(tmp_path):
    s, db, rid = _sched(tmp_path, Budget(gpu_hours=10, api_usd=1.0, wall_clock_hours=1))
    with pytest.raises(BudgetExceeded, match="api_usd"):
        s.run_batch([_sleep(0, seconds=1.5, api=0.5)])  # $0.5 spent: within budget
        s.run_batch([_sleep(1, api=2.0)])
    assert db.list_experiments(rid)[-1].status == ExperimentStatus.killed_budget


def test_stop_cancels(tmp_path):
    flag = {"stop": False}
    s, db, rid = _sched(tmp_path, Budget(gpu_hours=10, api_usd=10, wall_clock_hours=1), stop=lambda: flag["stop"])
    import threading

    threading.Timer(1.0, lambda: flag.update(stop=True)).start()
    with pytest.raises(RunStopped):
        s.run_batch([_sleep(0)])
    assert db.list_experiments(rid)[0].status == ExperimentStatus.cancelled


@pytest.mark.slow
def test_forklift_run_with_tiny_gpu_budget_is_budget_exceeded(tmp_path):
    """The acceptance check from the spec: gpu_hours: 0.01 -> run state budget_exceeded."""
    ex = EXAMPLES / "forklift_proximity"
    spec = yaml.safe_load((ex / "task_spec.yaml").read_text())
    spec["budget"]["gpu_hours"] = 0.01
    o = Orchestrator()
    rid = o.create_run(RunCreate(description=spec["title"], data_dir=str(ex / "data"), task_spec=spec,
                                 gate_mode="auto", labels_dir=str(ex / "labels")))
    assert o.drive(rid) == RunState.budget_exceeded
    run = o.db.get_run(rid)
    assert "gpu_hours" in run["error"]
    assert run["usage_json"]["gpu_seconds"] <= 0.01 * 3600 + 5  # killed promptly once the limit was crossed
    assert any(e.status == ExperimentStatus.killed_budget for e in o.db.list_experiments(rid))
    assert (o.run_dir(rid) / "run_report.md").exists()
