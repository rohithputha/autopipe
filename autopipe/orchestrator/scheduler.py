"""Experiment scheduler: launches jobs through a JobBackend, enforces budgets, records experiments."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from autopipe.contracts import Budget, BudgetUsage, ExperimentRecord, ExperimentStatus
from autopipe.runner.backends import JobBackend, JobHandle, JobSpec, JobStatus, read_progress, read_result
from autopipe.storage.db import DB, new_id

_CODE_HASH: str | None = None


def code_hash() -> str:
    """Hash of the autopipe package source (recorded on every experiment)."""
    global _CODE_HASH
    if _CODE_HASH is None:
        from autopipe import __version__
        from autopipe._frozen import FROZEN

        if FROZEN:  # the executable carries no source files: its release identifies the code
            _CODE_HASH = hashlib.sha256(f"autopipe-executable-{__version__}".encode()).hexdigest()[:16]
            return _CODE_HASH
        root = Path(__file__).resolve().parents[1]
        h = hashlib.sha256()
        for p in sorted(root.rglob("*")):
            if p.suffix in (".py", ".yaml") and "__pycache__" not in p.parts:
                h.update(p.relative_to(root).as_posix().encode())
                h.update(p.read_bytes())
        _CODE_HASH = h.hexdigest()[:16]
    return _CODE_HASH


class BudgetExceeded(RuntimeError):
    pass


class RunStopped(RuntimeError):
    pass


@dataclass
class JobRequest:
    candidate_id: str
    kind: str  # experiment | finetune | sleep
    config: dict[str, Any]
    hypothesis: str
    parent_id: str | None = None
    gpus: int = 1
    seed: int = 0
    expected_cost: float = 1.0  # relative, for cheapest-first ordering
    read_only_mounts: list[str] = field(default_factory=list)


@dataclass
class BudgetMeter:
    """Tracks spend for one run. Compute is metered as wall-seconds x max(1, gpus) per job (decision 0003)."""

    budget: Budget
    usage: BudgetUsage
    active_since: float = field(default_factory=time.time)

    def projected(self, running: dict[str, tuple[JobHandle, float]]) -> BudgetUsage:
        gpu = self.usage.gpu_seconds + sum(h.elapsed() * max(1, h.gpus) for h, _ in running.values())
        api = self.usage.api_usd + sum(api for _, api in running.values())
        wall = self.usage.wall_clock_s + (time.time() - self.active_since)
        return BudgetUsage(gpu_seconds=gpu, api_usd=api, wall_clock_s=wall)

    def exceeded(self, u: BudgetUsage) -> str | None:
        if u.gpu_seconds > self.budget.gpu_hours * 3600:
            return f"gpu_hours budget exceeded ({u.gpu_seconds / 3600:.4f} > {self.budget.gpu_hours})"
        if u.api_usd > self.budget.api_usd:
            return f"api_usd budget exceeded (${u.api_usd:.2f} > ${self.budget.api_usd})"
        if u.wall_clock_s > self.budget.wall_clock_hours * 3600:
            return f"wall_clock budget exceeded ({u.wall_clock_s / 3600:.3f}h > {self.budget.wall_clock_hours}h)"
        return None

    def checkpoint(self) -> None:
        now = time.time()
        self.usage.wall_clock_s += now - self.active_since
        self.active_since = now


class Scheduler:
    def __init__(self, db: DB, run_id: str, backend: JobBackend, meter: BudgetMeter, jobs_root: Path,
                 data_version: str, eval_version: str, parallelism: int = 2, poll_s: float = 0.5,
                 stop_check: Callable[[], bool] | None = None):
        self.db, self.run_id, self.backend, self.meter = db, run_id, backend, meter
        self.jobs_root, self.data_version, self.eval_version = jobs_root, data_version, eval_version
        self.parallelism, self.poll_s = max(1, parallelism), poll_s
        self.stop_check = stop_check or (lambda: False)

    def _save_usage(self, usage: BudgetUsage | None = None) -> None:
        u = usage or self.meter.usage
        self.db.update_run(self.run_id, usage_json=u.model_dump())

    def run_batch(self, reqs: list[JobRequest]) -> list[ExperimentRecord]:
        """Run requests cheapest-first with bounded parallelism. Raises BudgetExceeded / RunStopped after
        killing running jobs and marking their experiments."""
        queue = sorted(reqs, key=lambda r: r.expected_cost)
        running: dict[str, tuple[JobHandle, float]] = {}  # exp_id -> (handle, api_usd so far)
        done: list[ExperimentRecord] = []
        while queue or running:
            while queue and len(running) < self.parallelism:
                req = queue.pop(0)
                exp_id = new_id("exp")
                rec = ExperimentRecord(
                    id=exp_id, run_id=self.run_id, candidate_id=req.candidate_id, parent_id=req.parent_id,
                    config_json={"kind": req.kind, **req.config}, code_hash=code_hash(),
                    data_version=self.data_version, eval_version=self.eval_version, seed=req.seed,
                    status=ExperimentStatus.running, started_at=datetime.now(UTC),
                    notes=f"Hypothesis: {req.hypothesis}",
                )
                self.db.insert_experiment(rec)
                spec = JobSpec(job_id=exp_id, kind=req.kind, job_dir=str(self.jobs_root / exp_id),
                               config={**req.config, "seed": req.seed}, gpus=req.gpus,
                               read_only_mounts=req.read_only_mounts)
                try:
                    h = self.backend.submit(spec)
                except Exception as e:
                    self._finish(rec.id, ExperimentStatus.failed, f"job submission failed: {e}", None, 0.0, 0.0)
                    done.append(self.db.get_experiment(rec.id))
                    continue
                running[exp_id] = (h, 0.0)
                self.db.log(self.run_id, "experiment_started", f"{req.candidate_id}: {req.hypothesis}",
                            {"experiment_id": exp_id, "candidate_id": req.candidate_id})
            time.sleep(self.poll_s)
            # refresh API spend reported by jobs
            for eid, (h, _) in list(running.items()):
                prog = read_progress(h.job_dir)
                api = max((float(p.get("api_usd", 0.0)) for p in prog), default=0.0)
                running[eid] = (h, api)
            projected = self.meter.projected(running)
            self._save_usage(projected)
            reason = self.meter.exceeded(projected)
            stop = self.stop_check()
            if reason or stop:
                for eid, (h, api) in running.items():
                    self.backend.kill(h)
                    status = ExperimentStatus.killed_budget if reason else ExperimentStatus.cancelled
                    self._finish(eid, status, reason or "run stopped by user", None, h.elapsed() * max(1, h.gpus), api)
                    done.append(self.db.get_experiment(eid))
                self.meter.usage = projected
                self.meter.active_since = time.time()
                self._save_usage()
                if reason:
                    raise BudgetExceeded(reason)
                raise RunStopped("run stopped by user")
            for eid, (h, api) in list(running.items()):
                st = self.backend.poll(h)
                if st == JobStatus.running:
                    if h.elapsed() > 6 * 3600:
                        self.backend.kill(h)
                    continue
                gpu_s = h.elapsed() * max(1, h.gpus)
                result = read_result(h.job_dir)
                if result is not None and result.get("api_usd") is not None:
                    api = float(result["api_usd"])
                self.meter.usage.gpu_seconds += gpu_s
                self.meter.usage.api_usd += api
                del running[eid]
                if st == JobStatus.succeeded and result:
                    self._finish(eid, ExperimentStatus.succeeded, None, result, gpu_s, api,
                                 artifact=str(Path(h.job_dir) / "result.json"))
                else:
                    err = _job_error(h.job_dir) or self.backend.logs(h)[-1500:] or f"job ended with status {st}"
                    self._finish(eid, ExperimentStatus.failed, err, result, gpu_s, api)
                done.append(self.db.get_experiment(eid))
        self.meter.checkpoint()
        self._save_usage()
        return done

    def _finish(self, exp_id: str, status: ExperimentStatus, failure: str | None, result: dict[str, Any] | None,
                gpu_s: float, api: float, artifact: str | None = None) -> None:
        rec = self.db.get_experiment(exp_id)
        notes = rec.notes + (f"\nFailed: {failure}" if failure else "")
        metrics = {}
        if result:
            metrics = dict(result.get("metrics", {}))
            if result.get("constraint_violations"):
                metrics["constraint_violations"] = result["constraint_violations"]
            for k in ("model_uri", "n_auto_labels", "model_metrics"):
                if k in result:
                    metrics[k] = result[k]
        self.db.update_experiment(exp_id, status=status, finished_at=datetime.now(UTC), metrics_json=metrics,
                                  gpu_seconds=round(gpu_s, 3), api_usd=round(api, 6), notes=notes,
                                  artifact_uri=artifact)
        self.db.log(self.run_id, "experiment_finished",
                    f"{rec.candidate_id}: {status.value}" + (f" primary={metrics.get('primary'):.3f}"
                                                             if isinstance(metrics.get("primary"), float) else ""),
                    {"experiment_id": exp_id, "status": status.value, "metrics": metrics})


def _job_error(job_dir: str) -> str | None:
    p = Path(job_dir) / "error.json"
    if p.exists():
        import json

        e = json.loads(p.read_text())
        return f"{e.get('error')}\n{e.get('traceback', '')[-1200:]}"
    return None
