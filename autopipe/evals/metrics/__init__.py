"""Metric implementations (SPEC section 8.6). Pure functions over plain dicts; unit-tested on fixtures.

Label / prediction formats per item:
  temporal_events: {"events": [{"start_s", "end_s", "label"}]}
  detection:       {"boxes": [{"x1","y1","x2","y2","label","confidence"?, "t"?}]}
  classification:  {"label": str, "time_s": float|None}
  retrieval:       {"queries": [{"query", "relevant": [{"item","start_s","end_s"}]}]}   (references)
                   {"results": [{"query", "hits": [{"item","start_s","end_s","score"}]}]}   (predictions)
  extraction:      {"items": [{"text","speaker","time_s"}]}
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from autopipe.evals.metrics.classification import classification_metrics
from autopipe.evals.metrics.detection import detection_map
from autopipe.evals.metrics.extraction import judge_f1
from autopipe.evals.metrics.retrieval import recall_at_k
from autopipe.evals.metrics.temporal import event_f1

__all__ = ["classification_metrics", "compute_metrics", "detection_map", "event_f1", "judge_f1", "recall_at_k"]


def compute_metrics(primary: str, output_type: str, preds: list[dict[str, Any]], refs: list[dict[str, Any]],
                    judge: Callable[[str, str], bool] | None = None) -> dict[str, float]:
    """Compute the primary metric plus the natural companions for the output type.

    `preds[i]` and `refs[i]` refer to the same eval item. Returns a flat dict; the primary metric is
    stored under its own (lower-cased) name as well as under "primary".
    """
    name = primary.lower()
    out: dict[str, float] = {}
    if output_type == "temporal_events":
        m = re.search(r"iou([0-9.]+)", name)
        thr = float(m.group(1)) if m else 0.5
        out.update(event_f1([p.get("events", []) for p in preds], [r.get("events", []) for r in refs], thr))
        out[name] = out["f1"]
    elif output_type == "detection":
        m = re.search(r"map@([0-9.]+)", name)
        thr = float(m.group(1)) if m else 0.5
        res = detection_map([p.get("boxes", []) for p in preds], [r.get("boxes", []) for r in refs], thr)
        out.update(res)
        out[name] = res["map"]
    elif output_type == "classification":
        res = classification_metrics([p.get("label") for p in preds], [r.get("label") for r in refs],
                                     [p.get("time_s") for p in preds], [r.get("time_s") for r in refs])
        out.update(res)
        out[name] = res.get(name, res["accuracy"])
    elif output_type == "retrieval":
        m = re.search(r"recall@(\d+)", name)
        k = int(m.group(1)) if m else 5
        ps = [q for p in preds for q in p.get("results", [])]
        rs = [q for r in refs for q in r.get("queries", [])]
        out.update(recall_at_k(ps, rs, k))
        out[name] = out[f"recall@{k}"]
    elif output_type == "extraction":
        res = judge_f1([p.get("items", []) for p in preds], [r.get("items", []) for r in refs], judge)
        out.update(res)
        out[name] = res["f1"]
    else:
        raise ValueError(f"no metrics implemented for output type {output_type!r}")
    out["primary"] = out[name]
    return out
