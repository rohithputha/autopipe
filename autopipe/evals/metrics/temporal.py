"""Temporal event F1 at an IoU threshold (one-to-one greedy matching by IoU)."""

from __future__ import annotations

from typing import Any


def temporal_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    inter = max(0.0, min(a["end_s"], b["end_s"]) - max(a["start_s"], b["start_s"]))
    union = max(a["end_s"], b["end_s"]) - min(a["start_s"], b["start_s"])
    return inter / union if union > 0 else 0.0


def match_events(pred: list[dict[str, Any]], gt: list[dict[str, Any]], thr: float, match_labels: bool = True
                 ) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Return (matches[(pred_i, gt_j, iou)], unmatched_pred, unmatched_gt)."""
    pairs = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if match_labels and p.get("label") != g.get("label"):
                continue
            s = temporal_iou(p, g)
            if s >= thr:
                pairs.append((s, i, j))
    pairs.sort(key=lambda x: -x[0])
    used_p, used_g, matches = set(), set(), []
    for s, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        matches.append((i, j, s))
    return (matches, [i for i in range(len(pred)) if i not in used_p], [j for j in range(len(gt)) if j not in used_g])


def event_f1(preds: list[list[dict[str, Any]]], gts: list[list[dict[str, Any]]], thr: float = 0.5,
             match_labels: bool = True) -> dict[str, float]:
    if len(preds) != len(gts):
        raise ValueError("preds and gts must have one entry per item")
    tp = fp = fn = 0
    for p, g in zip(preds, gts, strict=True):
        m, up, ug = match_events(p, g, thr, match_labels)
        tp += len(m)
        fp += len(up)
        fn += len(ug)
    if tp + fp + fn == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "fp": 0, "fn": 0}
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
