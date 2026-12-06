"""Score an agent-written candidate on the dev split (shown to the agent) and the hidden test split.

Two jobs per submission, both through JobBackend:
  1. `code_prepare` - snapshot the candidate, create a virtualenv, install requirements.txt, run setup.sh.
     Network allowed (pip, model downloads).
  2. `code_predict` - run predict() over dev + test media with the snapshot's interpreter. No network on the
     docker backend. Labels never enter either job: predictions come back and metrics are computed here.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from autopipe.contracts import TaskSpec
from autopipe.evals.harness import _duration_s, _empty_pred, check_constraints, item_score
from autopipe.evals.metrics import compute_metrics
from autopipe.evals.versioning import EvalSet
from autopipe.research.contract import check_prediction
from autopipe.runner.backends import JobBackend, JobSpec, JobStatus, read_result

HARNESS = Path(__file__).with_name("predict_harness.py")
IGNORE = shutil.ignore_patterns(".venv", "__pycache__", "*.pyc", ".git", "data", "outputs")


class ScoringError(RuntimeError):
    pass


@dataclass
class SplitScore:
    metrics: dict[str, float]
    per_item: list[dict[str, Any]]
    violations: list[str] = field(default_factory=list)

    @property
    def primary(self) -> float:
        return float(self.metrics.get("primary", 0.0))


@dataclass
class SubmissionScore:
    dev: SplitScore
    test: SplitScore
    import_error: str | None
    compute_seconds: float
    snapshot_dir: str
    log_tail: str = ""


# ------------------------------------------------------------------------------------------------ job bodies
def prepare_job(cfg: dict[str, Any], job_dir: Path) -> dict[str, Any]:
    """Runs inside the job: snapshot + venv + requirements + setup.sh."""
    src, snap = Path(cfg["candidate_dir"]), Path(cfg["snapshot_dir"])
    if snap.exists():
        shutil.rmtree(snap)
    shutil.copytree(src, snap, ignore=IGNORE)
    if not (snap / "predict.py").exists():
        raise ScoringError("candidate has no predict.py")
    log: list[str] = []
    from autopipe._frozen import FROZEN, host_python

    py = host_python()
    # the executable has no Python packages to share, so its candidates always get their own virtualenv
    if FROZEN or (snap / "requirements.txt").exists() or (snap / "setup.sh").exists():
        venv = snap / ".venv"
        _run([py, "-m", "venv", "--system-site-packages", str(venv)], snap, log, 600)
        py = str(venv / "bin" / "python")
        if (snap / "requirements.txt").exists():
            _run([py, "-m", "pip", "install", "-q", "-r", "requirements.txt"], snap, log, 1800)
        if (snap / "setup.sh").exists():
            _run(["/bin/bash", "setup.sh"], snap, log, 3600, env_python=py)
    return {"python": py, "log": "\n".join(log)[-4000:]}


def predict_job(cfg: dict[str, Any], job_dir: Path) -> dict[str, Any]:
    """Runs inside the job: call predict() over every request with the snapshot's interpreter."""
    req = job_dir / "requests.json"
    req.write_text(json.dumps(cfg["requests"]))
    out = job_dir / "predictions.jsonl"
    proc = subprocess.run([cfg["python"], str(HARNESS), cfg["snapshot_dir"], str(req), str(out)],
                          capture_output=True, text=True, timeout=float(cfg.get("timeout_s", 3600)),
                          cwd=cfg["snapshot_dir"])
    return {"returncode": proc.returncode, "stderr": proc.stderr[-4000:], "predictions_path": str(out)}


def _run(cmd: list[str], cwd: Path, log: list[str], timeout: float, env_python: str | None = None) -> None:
    import os

    env = dict(os.environ)
    if env_python:
        env["PATH"] = f"{Path(env_python).parent}{os.pathsep}{env.get('PATH', '')}"
        env["VIRTUAL_ENV"] = str(Path(env_python).parent.parent)
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=env)
    log.append(f"$ {' '.join(cmd)}\n{p.stdout[-1500:]}{p.stderr[-1500:]}")
    if p.returncode != 0:
        raise ScoringError(f"`{' '.join(cmd)}` failed (exit {p.returncode}):\n{p.stderr[-2000:] or p.stdout[-2000:]}")


# ------------------------------------------------------------------------------------------------ host side
class JobRunner:
    """Runs one job to completion, metering compute and honouring stop/budget checks."""

    def __init__(self, backend: JobBackend, on_compute: Any = None, should_stop: Any = None,
                 poll_s: float = 0.5):
        self.backend, self.poll_s = backend, poll_s
        self.on_compute = on_compute or (lambda s: None)
        self.should_stop = should_stop or (lambda: None)
        self._lock = threading.Lock()

    def run(self, spec: JobSpec) -> tuple[dict[str, Any], float]:
        h = self.backend.submit(spec)
        last = 0.0
        while True:
            time.sleep(self.poll_s)
            el = h.elapsed() * max(1, h.gpus)
            self.on_compute(el - last)
            last = el
            reason = self.should_stop()
            if reason:
                self.backend.kill(h)
                raise ScoringError(f"scoring stopped: {reason}")
            if h.elapsed() > spec.timeout_s:
                self.backend.kill(h)
                raise ScoringError(f"scoring job exceeded {spec.timeout_s:.0f}s")
            st = self.backend.poll(h)
            if st == JobStatus.running:
                continue
            res = read_result(h.job_dir)
            if st != JobStatus.succeeded or res is None:
                err = Path(h.job_dir) / "error.json"
                msg = json.loads(err.read_text()).get("error") if err.exists() else self.backend.logs(h)[-1500:]
                raise ScoringError(f"{spec.kind} job failed: {msg}")
            return res, last


def score_submission(spec: TaskSpec, candidate_dir: str | Path, dev: EvalSet, test: EvalSet, runner: JobRunner,
                     work_dir: Path, sub_id: str, gpus: int = 0, timeout_s: float = 3600) -> SubmissionScore:
    work_dir.mkdir(parents=True, exist_ok=True)
    snap = work_dir / "snapshot"
    media_dirs = sorted({str(Path(i.media).parent if Path(i.media).is_file() else Path(i.media))
                         for i in dev.items + test.items})
    prep, s1 = runner.run(JobSpec(job_id=f"{sub_id}-prep", kind="code_prepare", job_dir=str(work_dir / "prep"),
                                  config={"candidate_dir": str(Path(candidate_dir).resolve()),
                                          "snapshot_dir": str(snap)},
                                  network=True, read_only_mounts=[str(Path(candidate_dir).resolve())],
                                  timeout_s=timeout_s))
    requests = [{"item_id": f"{split}:{i.item_id}", "media": i.media, "inputs": i.inputs}
                for split, es in (("dev", dev), ("test", test)) for i in es.items]
    pred_res, s2 = runner.run(JobSpec(job_id=f"{sub_id}-pred", kind="code_predict",
                                      job_dir=str(work_dir / "predict"), gpus=gpus, timeout_s=timeout_s,
                                      config={"python": prep["python"], "snapshot_dir": str(snap),
                                              "requests": requests, "timeout_s": timeout_s},
                                      read_only_mounts=media_dirs))
    lines = [json.loads(x) for x in Path(pred_res["predictions_path"]).read_text().splitlines() if x.strip()]
    by_id = {r["item_id"]: r for r in lines}
    imp = by_id.get("__import__", {})
    ot = spec.output.type.value
    scores = {}
    for split, es in (("dev", dev), ("test", test)):
        scores[split] = _score_split(spec, ot, es, {k.split(":", 1)[1]: v for k, v in by_id.items()
                                                    if k.startswith(split + ":")})
    return SubmissionScore(scores["dev"], scores["test"], imp.get("error"), s1 + s2, str(snap),
                           log_tail=(prep.get("log", "") + "\n" + pred_res.get("stderr", ""))[-3000:])


def _score_split(spec: TaskSpec, ot: str, es: EvalSet, recs: dict[str, dict[str, Any]]) -> SplitScore:
    preds: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    lat: list[float] = []
    for it in es.items:
        r = recs.get(it.item_id, {"error": "no prediction (crashed earlier?)"})
        pred = r.get("pred")
        problem = r.get("error") or check_prediction(ot, pred)
        pred_view: dict[str, Any]
        if problem or not isinstance(pred, dict):
            pred_view = {"error": str(problem)[-1500:]}
            preds.append(_empty_pred(ot))
        else:
            pred_view = pred
            preds.append(pred)
        refs.append(it.labels)
        dur = _duration_s(it)
        if dur > 0 and "wall_s" in r and not Path(it.media).is_dir():
            lat.append(float(r["wall_s"]) / (dur / 60.0))
        per_item.append({"item_id": it.item_id, "media": it.media, "stratum": it.stratum, "pred": pred_view,
                         "ref": it.labels, "score": item_score(ot, pred_view, it.labels),
                         "wall_s": r.get("wall_s")})
    metrics = compute_metrics(spec.metric.primary, ot, preds, refs) if es.items else {"primary": 0.0}
    metrics.update({"n_items": float(len(es.items)),
                    "n_errors": float(sum(1 for p in per_item if "error" in (p["pred"] or {}))),
                    # measured on the scoring host, not estimated from a registry
                    "latency_per_minute_s": float(np.mean(lat)) if lat else 0.0,
                    "api_usd_per_hour_video": 0.0})
    return SplitScore(metrics, per_item, check_constraints(spec, metrics))


def feedback_for_agent(score: SubmissionScore, spec: TaskSpec, n_cases: int = 8) -> dict[str, Any]:
    """What the Engineer agent is allowed to see: dev metrics and dev failure cases. Never test results."""
    cases = sorted(score.dev.per_item, key=lambda r: r["score"])[:n_cases]
    return {
        "dev_metrics": {k: round(v, 4) if isinstance(v, float) else v for k, v in score.dev.metrics.items()},
        "primary_metric": spec.metric.primary, "min_acceptable": spec.metric.min_acceptable,
        "constraint_violations": score.dev.violations,
        "import_error": score.import_error,
        "failure_cases": [{"item_id": c["item_id"], "file": Path(c["media"]).name, "stratum": c["stratum"],
                           "score": round(c["score"], 3), "prediction": c["pred"], "reference": c["ref"]}
                          for c in cases],
        "setup_and_runtime_log_tail": score.log_tail[-1500:],
    }
