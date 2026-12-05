"""DockerBackend: jobs run in containers with no network; budget kills reach containers too."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from autopipe.contracts import Budget, BudgetUsage, ExperimentStatus
from autopipe.orchestrator.scheduler import BudgetExceeded, BudgetMeter, JobRequest, Scheduler
from autopipe.runner.backends import RUNNER_IMAGE, DockerBackend
from autopipe.storage.db import DB


def _image_ok() -> bool:
    if not shutil.which("docker") or subprocess.run(["docker", "info"], capture_output=True).returncode:
        return False
    if subprocess.run(["docker", "image", "inspect", RUNNER_IMAGE], capture_output=True).returncode:
        from autopipe.packager import build_runner_image

        try:
            build_runner_image()
        except Exception:
            return False
    return True


pytestmark = [pytest.mark.docker, pytest.mark.slow]


@pytest.fixture(scope="module")
def runner_image():
    if not _image_ok():
        pytest.skip("docker / runner image not available")


def _sched(tmp_path, budget):
    db = DB()
    rid = db.create_run(description="docker", data_dir=str(tmp_path), gate_mode="auto", options_json={})
    return Scheduler(db, rid, DockerBackend(), BudgetMeter(budget, BudgetUsage()), tmp_path / "jobs", "d", "e",
                     poll_s=0.5), db, rid


def test_docker_job_succeeds(runner_image, tmp_path, autopipe_home):
    s, db, rid = _sched(tmp_path, Budget(gpu_hours=1, api_usd=1, wall_clock_hours=1))
    recs = s.run_batch([JobRequest(candidate_id="c", kind="sleep", hypothesis="h", config={"seconds": 1})])
    assert recs[0].status == ExperimentStatus.succeeded, recs[0].notes


def test_docker_job_killed_on_budget(runner_image, tmp_path, autopipe_home):
    s, db, rid = _sched(tmp_path, Budget(gpu_hours=0.001, api_usd=1, wall_clock_hours=1))
    with pytest.raises(BudgetExceeded):
        s.run_batch([JobRequest(candidate_id="c", kind="sleep", hypothesis="h", config={"seconds": 60})])
    assert db.list_experiments(rid)[0].status == ExperimentStatus.killed_budget
    out = subprocess.run(["docker", "ps", "-q", "--filter", f"name=autopipe-{db.list_experiments(rid)[0].id}"],
                         capture_output=True, text=True)
    assert out.stdout.strip() == ""  # container is gone
