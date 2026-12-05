"""Entry point executed inside a job (subprocess or container): `python -m autopipe.runner.job_entry <job_dir>`."""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

from autopipe.contracts import PipelineManifest, TaskSpec
from autopipe.evals.versioning import EvalStore
from autopipe.registry import ModelRegistry


class Progress:
    def __init__(self, job_dir: Path):
        self.path = job_dir / "progress.jsonl"

    def emit(self, **kw: Any) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps({"ts": time.time(), **kw}, default=str) + "\n")


def run_experiment(cfg: dict[str, Any], job_dir: Path, prog: Progress) -> dict[str, Any]:
    from autopipe.evals.harness import evaluate_pipeline

    spec = TaskSpec.model_validate(cfg["task_spec"])
    manifest = PipelineManifest.model_validate(cfg["manifest"])
    es = EvalStore(cfg["eval_root"]).load(spec.task_id, int(cfg["eval_version"]))
    reg = ModelRegistry.default()
    state = {"api_usd": 0.0}

    def progress(done: int, total: int) -> None:
        prog.emit(kind="progress", done=done, total=total, api_usd=state["api_usd"])

    res = evaluate_pipeline(manifest, es, spec, registry=reg, workdir=job_dir / "work", seed=int(cfg.get("seed", 0)),
                            progress=progress)
    prog.emit(kind="done", api_usd=res.cost.api_usd)
    per_item = []
    for r in res.per_item:
        pred = {k: v for k, v in r["pred"].items() if k != "traceback"}
        per_item.append({**r, "pred": pred})
    return {"metrics": res.metrics, "per_item": per_item, "cost": res.cost.as_dict(),
            "constraint_violations": res.constraint_violations, "api_usd": res.cost.api_usd,
            "sim_gpu_seconds": res.cost.gpu_seconds}


def run_finetune(cfg: dict[str, Any], job_dir: Path, prog: Progress) -> dict[str, Any]:
    from autopipe.blocks.training import auto_label, finetune_detector

    es = EvalStore(cfg["eval_root"]).load(cfg["task_id"], int(cfg["eval_version"]))
    reg = ModelRegistry.default()
    prog.emit(kind="phase", phase="auto_label")
    al = auto_label(cfg["train_media"], cfg["teacher"], cfg["classes"], job_dir / "auto_labels.jsonl", reg,
                    fps=float(cfg.get("fps", 5.0)), deploy_target=cfg.get("deploy_target", "gpu_t4"), exclude=es)
    prog.emit(kind="phase", phase="finetune", n_boxes=al.n_boxes, api_usd=al.api_usd)
    if al.n_boxes < int(cfg.get("min_auto_labels", 0)):
        raise RuntimeError(f"only {al.n_boxes} auto-labels (< {cfg['min_auto_labels']} required)")
    entry = finetune_detector(al.path, cfg["classes"], job_dir / "weights", reg, cfg["model_name"], es, cfg["teacher"],
                              seed=int(cfg.get("seed", 0)))
    return {"model_uri": entry.uri, "n_auto_labels": al.n_boxes, "n_frames": al.n_frames,
            "train_media_hashes": al.media_hashes, "model_metrics": entry.metrics, "api_usd": al.api_usd,
            "sim_gpu_seconds": al.gpu_seconds}


def run_sleep(cfg: dict[str, Any], job_dir: Path, prog: Progress) -> dict[str, Any]:
    """Test helper: sleep, emitting progress."""
    end = time.time() + float(cfg.get("seconds", 1.0))
    while time.time() < end:
        prog.emit(kind="progress", api_usd=float(cfg.get("api_usd_per_tick", 0.0)))
        time.sleep(0.5)
    return {"slept": cfg.get("seconds", 1.0)}


def run_code_prepare(cfg: dict[str, Any], job_dir: Path, prog: Progress) -> dict[str, Any]:
    from autopipe.research.scoring import prepare_job

    return prepare_job(cfg, job_dir)


def run_code_predict(cfg: dict[str, Any], job_dir: Path, prog: Progress) -> dict[str, Any]:
    from autopipe.research.scoring import predict_job

    return predict_job(cfg, job_dir)


KINDS = {"experiment": run_experiment, "finetune": run_finetune, "sleep": run_sleep,
         "code_prepare": run_code_prepare, "code_predict": run_code_predict}


def main(job_dir_arg: str) -> int:
    job_dir = Path(job_dir_arg)
    job = json.loads((job_dir / "job.json").read_text())
    prog = Progress(job_dir)
    prog.emit(kind="started", job_id=job["job_id"])
    try:
        result = KINDS[job["kind"]](job["config"], job_dir, prog)
        (job_dir / "result.json").write_text(json.dumps({"ok": True, **result}, default=str))
        return 0
    except Exception as e:
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        (job_dir / "error.json").write_text(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}",
                                                        "traceback": tb[-4000:]}))
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
