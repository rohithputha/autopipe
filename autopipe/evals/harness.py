"""Run a pipeline over a frozen eval set and score it."""

from __future__ import annotations

import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from autopipe.blocks.base import CostMeter
from autopipe.contracts import PipelineManifest, TaskSpec
from autopipe.evals.metrics import compute_metrics, detection_map, event_f1
from autopipe.evals.metrics.extraction import judge_f1, overlap_judge
from autopipe.evals.versioning import EvalItem, EvalSet
from autopipe.media import video_info
from autopipe.pipelines.runtime import PipelineResult, run_pipeline


def result_to_prediction(output_type: str, res: PipelineResult) -> dict[str, Any]:
    """Convert pipeline outputs into the metric label format for the task's output type."""
    by_type = {t: res.outputs[ref] for ref, t in res.output_types.items()}
    if output_type == "temporal_events":
        evs = by_type.get("events", [])
        return {"events": [e.model_dump() for e in evs]}
    if output_type == "detection":
        boxes = by_type.get("boxes", [])
        return {"boxes": [{"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "label": d.label, "confidence": d.score,
                           "t": fd.t} for fd in boxes for d in fd.dets]}
    if output_type == "classification":
        o = by_type.get("outcome")
        return {"label": o.label, "time_s": o.time_s, "confidence": o.confidence} if o else {"label": None}
    if output_type == "retrieval":
        return {"results": [r.model_dump() for r in by_type.get("retrieval", [])]}
    if output_type == "extraction":
        return {"items": [i.model_dump() for i in by_type.get("items", [])]}
    raise ValueError(f"unsupported output type {output_type}")


def item_score(output_type: str, pred: dict[str, Any], ref: dict[str, Any]) -> float:
    """Per-item score in [0, 1] used to rank failure cases (lower = worse)."""
    if "error" in pred:
        return 0.0
    if output_type == "temporal_events":
        return event_f1([pred.get("events", [])], [ref.get("events", [])])["f1"]
    if output_type == "detection":
        if not ref.get("boxes") and not pred.get("boxes"):
            return 1.0
        return detection_map([pred.get("boxes", [])], [ref.get("boxes", [])])["map"]
    if output_type == "classification":
        ok = pred.get("label") == ref.get("label")
        if ok and pred.get("time_s") is not None and ref.get("time_s") is not None:
            return max(0.0, 1.0 - abs(pred["time_s"] - ref["time_s"]) / 5.0)
        return float(ok)
    if output_type == "extraction":
        return judge_f1([pred.get("items", [])], [ref.get("items", [])])["f1"]
    if output_type == "retrieval":
        return 1.0
    return 0.0


@dataclass
class EvalResult:
    metrics: dict[str, float]
    per_item: list[dict[str, Any]]
    cost: CostMeter
    constraint_violations: list[str] = field(default_factory=list)

    def failure_cases(self, n: int = 10) -> list[dict[str, Any]]:
        return sorted(self.per_item, key=lambda r: r["score"])[:n]


def _duration_s(item: EvalItem) -> float:
    p = Path(item.media)
    try:
        if p.is_dir():
            return sum(video_info(x).duration_s for x in p.iterdir() if x.suffix == ".mp4")
        return video_info(p).duration_s
    except Exception:
        return 0.0


def evaluate_pipeline(manifest: PipelineManifest, eval_set: EvalSet, spec: TaskSpec, registry: Any = None,
                      workdir: str | Path = ".", seed: int = 0, judge: Any = None,
                      progress: Any = None) -> EvalResult:
    preds: list[dict[str, Any]] = []
    refs: list[dict[str, Any]] = []
    per_item: list[dict[str, Any]] = []
    total = CostMeter()
    lat_items, wall_items, lat_per_min = [], [], []
    durations = 0.0
    items = eval_set.active_items()
    for k, item in enumerate(items):
        t0 = time.perf_counter()
        try:
            res = run_pipeline(manifest, item.media, registry=registry, deploy_target=spec.constraints.deploy_target,
                               seed=seed, workdir=Path(workdir) / "items" / item.item_id, extra_inputs=item.inputs)
            pred = result_to_prediction(spec.output.type.value, res)
            total.merge(res.cost)
            lat_items.append(res.cost.deploy_latency_s)
            dur = _duration_s(item)
            durations += dur
            if dur > 0 and not Path(item.media).is_dir():
                lat_per_min.append(res.cost.deploy_latency_s / (dur / 60.0))
        except Exception as e:  # a failing item is a scored failure, not a crash
            pred = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()[-2000:]}
        wall_items.append(time.perf_counter() - t0)
        preds.append(pred if "error" not in pred else _empty_pred(spec.output.type.value))
        refs.append(item.labels)
        per_item.append({"item_id": item.item_id, "media": item.media, "stratum": item.stratum, "pred": pred,
                         "ref": item.labels, "score": item_score(spec.output.type.value, pred, item.labels)})
        if progress:
            progress(k + 1, len(items))
    if judge is None and spec.output.type.value == "extraction":
        judge = overlap_judge()
    metrics = compute_metrics(spec.metric.primary, spec.output.type.value, preds, refs, judge=judge)
    errors = sum(1 for r in per_item if "error" in r["pred"])
    metrics.update({
        "n_items": float(len(items)),
        "n_errors": float(errors),
        "latency_p95_ms": float(np.percentile(lat_items, 95) * 1000) if lat_items else 0.0,
        "wall_p95_ms": float(np.percentile(wall_items, 95) * 1000) if wall_items else 0.0,
        "latency_per_minute_s": float(np.mean(lat_per_min)) if lat_per_min else 0.0,
        "api_usd": total.api_usd,
        "api_usd_per_hour_video": total.api_usd / (durations / 3600.0) if durations else 0.0,
    })
    violations = check_constraints(spec, metrics)
    return EvalResult(metrics, per_item, total, violations)


def _empty_pred(output_type: str) -> dict[str, Any]:
    empty: dict[str, dict[str, Any]] = {"temporal_events": {"events": []}, "detection": {"boxes": []}, "classification": {"label": None},
            "retrieval": {"results": []}, "extraction": {"items": []}}
    return empty[output_type]


def check_constraints(spec: TaskSpec, metrics: dict[str, float]) -> list[str]:
    v = []
    c = spec.constraints
    if c.max_latency_per_minute_video_s and metrics.get("latency_per_minute_s", 0) > c.max_latency_per_minute_video_s:
        v.append(f"latency {metrics['latency_per_minute_s']:.1f}s per video-minute on {c.deploy_target.value} "
                 f"exceeds {c.max_latency_per_minute_video_s}s")
    if c.max_cost_per_hour_video_usd is not None and metrics.get("api_usd_per_hour_video", 0) > c.max_cost_per_hour_video_usd:
        v.append(f"cost ${metrics['api_usd_per_hour_video']:.2f} per video-hour exceeds ${c.max_cost_per_hour_video_usd}")
    if c.max_latency_per_item_s and metrics.get("latency_p95_ms", 0) / 1000 > c.max_latency_per_item_s:
        v.append(f"p95 latency {metrics['latency_p95_ms']:.0f}ms exceeds {c.max_latency_per_item_s}s per item")
    if metrics.get("n_errors", 0) > 0:
        v.append(f"{int(metrics['n_errors'])} eval item(s) failed to run")
    return v
