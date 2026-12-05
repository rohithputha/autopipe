"""Retrieval recall@k for temporal clip search.

A retrieved window is relevant if it is from the same item and overlaps a relevant span with
temporal IoU >= `iou_thr`. recall@k per query = |relevant spans found in top-k| / min(k, |relevant spans|),
averaged over queries (so a query with one relevant clip scores 1 if that clip is in the top k).
"""

from __future__ import annotations

from typing import Any

from autopipe.evals.metrics.temporal import temporal_iou


def recall_at_k(results: list[dict[str, Any]], refs: list[dict[str, Any]], k: int = 5, iou_thr: float = 0.5
                ) -> dict[str, float]:
    by_q = {r["query"]: r.get("hits", []) for r in results}
    scores, mrr = [], []
    for ref in refs:
        rel = ref.get("relevant", [])
        if not rel:
            continue
        hits = by_q.get(ref["query"], [])[:k]
        found: set[int] = set()
        first_rank = None
        for rank, h in enumerate(hits, 1):
            for j, r in enumerate(rel):
                if h.get("item") == r.get("item") and temporal_iou(h, r) >= iou_thr:
                    found.add(j)
                    first_rank = first_rank or rank
        scores.append(len(found) / min(k, len(rel)))
        mrr.append(1.0 / first_rank if first_rank else 0.0)
    return {f"recall@{k}": sum(scores) / len(scores) if scores else 0.0,
            "mrr": sum(mrr) / len(mrr) if mrr else 0.0, "n_queries": float(len(scores))}
