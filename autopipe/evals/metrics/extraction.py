"""Judge-based F1 for extracted items (e.g. meeting action items)."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

STOPWORDS = {
    "a", "an", "the", "to", "of", "and", "or", "for", "on", "in", "by", "i", "i'll", "will", "you", "we", "it",
    "is", "be", "can", "could", "please", "that", "this", "with", "me", "my", "our", "your", "us", "let's", "make",
    "sure", "going", "need", "should", "would", "so", "then", "also", "okay", "ok", "yeah", "am", "are",
}


def content_words(s: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9']+", s.lower()) if w not in STOPWORDS and len(w) > 1}


def overlap_judge(threshold: float = 0.5) -> Callable[[str, str], bool]:
    """Offline judge: Jaccard overlap of content words >= threshold."""

    def judge(pred: str, ref: str) -> bool:
        a, b = content_words(pred), content_words(ref)
        if not a or not b:
            return False
        return len(a & b) / len(a | b) >= threshold or len(a & b) / len(b) >= 0.8

    return judge


def judge_f1(preds: list[list[dict[str, Any]]], refs: list[list[dict[str, Any]]],
             judge: Callable[[str, str], bool] | None = None, time_tol_s: float | None = None) -> dict[str, float]:
    judge = judge or overlap_judge()
    tp = fp = fn = 0
    for ps, rs in zip(preds, refs, strict=True):
        used: set[int] = set()
        for p in ps:
            hit = None
            for j, r in enumerate(rs):
                if j in used:
                    continue
                if time_tol_s is not None and abs(float(p.get("time_s", 0)) - float(r.get("time_s", 0))) > time_tol_s:
                    continue
                if judge(p["text"], r["text"]):
                    hit = j
                    break
            if hit is None:
                fp += 1
            else:
                used.add(hit)
                tp += 1
        fn += len(rs) - len(used)
    precision = tp / (tp + fp) if tp + fp else (1.0 if not fn else 0.0)
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
