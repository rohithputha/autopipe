"""Labeling-task export for the confirmation UI, and the simulated reviewer used by unattended runs."""

from __future__ import annotations

import urllib.parse
from typing import Any

from autopipe.agents.eval_builder.schemas import LabelingTask, ReviewDecision
from autopipe.evals.harness import item_score
from autopipe.evals.versioning import EvalSet
from autopipe.media import media_kind


def labeling_tasks(es: EvalSet, run_id: str) -> list[LabelingTask]:
    out = []
    for it in es.items:
        if not it.needs_review:
            continue
        out.append(LabelingTask(
            item_id=it.item_id,
            media_url=f"/runs/{run_id}/media?path={urllib.parse.quote(it.media)}",
            media_kind="corpus" if es.output_type == "retrieval" else media_kind(it.media),
            output_type=es.output_type,
            auto_labels=it.auto_labels or it.labels,
            stratum=it.stratum,
            status=it.status.value,
        ))
    return out


class SimulatedReviewer:
    """TEST TOOLING: stands in for a human at Gate 1 using reference labels.

    Accepts an auto label when it agrees with the reference (item score >= `accept_at`), otherwise
    'fixes' it to the reference. Used only for unattended example runs (gate_mode=auto) and is
    disclosed in the Run Report.
    """

    def __init__(self, references: dict[str, Any], accept_at: float = 0.9):
        self.refs = references
        self.accept_at = accept_at

    def review(self, es: EvalSet) -> list[ReviewDecision]:
        from autopipe.examples_util import strip_labels

        out = []
        for it in es.items:
            if not it.needs_review:
                continue
            key = "__corpus__" if es.output_type == "retrieval" else it.media.rsplit("/", 1)[-1]
            ref = self.refs.get(key)
            if ref is None:
                out.append(ReviewDecision(item_id=it.item_id, action="accept"))
                continue
            ref = strip_labels(es.output_type, ref)
            score = item_score(es.output_type, it.auto_labels or {}, ref)
            if es.output_type == "retrieval":
                score = 1.0 if (it.auto_labels or {}).get("queries") == ref.get("queries") else 0.0
            if score >= self.accept_at:
                out.append(ReviewDecision(item_id=it.item_id, action="accept"))
            else:
                out.append(ReviewDecision(item_id=it.item_id, action="fix", labels=ref))
        return out
