"""Detection mAP (VOC-style all-point interpolated AP per class, averaged over classes with GT)."""

from __future__ import annotations

from typing import Any

import numpy as np


def box_iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    ix = max(0.0, min(a["x2"], b["x2"]) - max(a["x1"], b["x1"]))
    iy = max(0.0, min(a["y2"], b["y2"]) - max(a["y1"], b["y1"]))
    inter = ix * iy
    ua = (a["x2"] - a["x1"]) * (a["y2"] - a["y1"]) + (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) - inter
    return inter / ua if ua > 0 else 0.0


def average_precision(recall: np.ndarray, precision: np.ndarray) -> float:
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.flatnonzero(mrec[1:] != mrec[:-1])
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _same_frame(a: dict[str, Any], b: dict[str, Any], tol: float) -> bool:
    return abs(float(a.get("t", 0.0)) - float(b.get("t", 0.0))) <= tol


def detection_map(preds: list[list[dict[str, Any]]], gts: list[list[dict[str, Any]]], iou_thr: float = 0.5,
                  time_tol: float = 1e-3) -> dict[str, float]:
    if len(preds) != len(gts):
        raise ValueError("preds and gts must have one entry per item")
    classes = sorted({g["label"] for gs in gts for g in gs})
    aps: dict[str, float] = {}
    tot_tp = tot_fp = tot_gt = 0
    for c in classes:
        n_gt = sum(1 for gs in gts for g in gs if g["label"] == c)
        dets = [(float(p.get("confidence", 1.0)), i, p) for i, ps in enumerate(preds) for p in ps if p["label"] == c]
        dets.sort(key=lambda x: -x[0])
        used: set[tuple[int, int]] = set()
        tp = np.zeros(len(dets))
        fp = np.zeros(len(dets))
        for k, (_, i, p) in enumerate(dets):
            best, best_j = 0.0, -1
            for j, g in enumerate(gts[i]):
                if g["label"] != c or (i, j) in used or not _same_frame(p, g, time_tol):
                    continue
                s = box_iou(p, g)
                if s > best:
                    best, best_j = s, j
            if best >= iou_thr:
                tp[k] = 1
                used.add((i, best_j))
            else:
                fp[k] = 1
        ctp, cfp = np.cumsum(tp), np.cumsum(fp)
        rec = ctp / max(1, n_gt)
        prec = ctp / np.maximum(1e-9, ctp + cfp)
        aps[c] = average_precision(rec, prec) if len(dets) else 0.0
        tot_tp += int(tp.sum())
        tot_fp += int(fp.sum())
        tot_gt += n_gt
    out: dict[str, float] = {"map": float(np.mean(list(aps.values()))) if aps else 0.0}
    out.update({f"ap_{c}": v for c, v in aps.items()})
    out["precision"] = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    out["recall"] = tot_tp / tot_gt if tot_gt else 0.0
    return out
