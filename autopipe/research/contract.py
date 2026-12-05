"""The contract between the platform and agent-written candidates.

A candidate is a directory the Engineer agent writes:

    candidate/
      predict.py        def predict(input_path: str, inputs: dict) -> dict      (required)
      requirements.txt  extra pip packages (optional)
      setup.sh          extra setup, run once before scoring with network access (optional)
      weights/ ...      anything predict.py loads, referenced relative to its own file
      NOTES.md          approach, what was tried, known weaknesses (required for export)

`predict` is called once per input file (video, image, audio) - or, for retrieval tasks, once with the corpus
directory and `inputs={"queries": [...]}` - and returns the task's output format (OUTPUT_FORMATS below).
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Any

from autopipe.contracts import TaskSpec
from autopipe.evals.versioning import EvalItem, EvalSet

OUTPUT_FORMATS: dict[str, str] = {
    "temporal_events": '{"events": [{"start_s": float, "end_s": float, "label": str, "confidence": float}]}',
    "detection": '{"boxes": [{"label": str, "x1": float, "y1": float, "x2": float, "y2": float, '
                 '"confidence": float, "t": float}]}   # pixel coords; t = frame time in seconds (0.0 for images)',
    "classification": '{"label": str, "time_s": float | null, "confidence": float}',
    "retrieval": '{"results": [{"query": str, "hits": [{"video": str (file name), "start_s": float, '
                 '"end_s": float, "score": float}]}]}   # hits sorted best first',
    "extraction": '{"items": [{"text": str, "speaker": str | null, "time_s": float | null}]}',
}

REQUIRED_KEYS = {"temporal_events": "events", "detection": "boxes", "classification": "label",
                 "retrieval": "results", "extraction": "items"}


def check_prediction(output_type: str, pred: Any) -> str | None:
    """Return a problem description, or None if `pred` has the required shape."""
    if not isinstance(pred, dict):
        return f"predict() must return a dict, got {type(pred).__name__}"
    key = REQUIRED_KEYS[output_type]
    if key not in pred:
        return f"missing key {key!r}; expected {OUTPUT_FORMATS[output_type]}"
    if key != "label" and not isinstance(pred[key], list):
        return f"{key!r} must be a list"
    return None


def contract_text(spec: TaskSpec) -> str:
    ot = spec.output.type.value
    return f"""## Candidate contract
Write your candidate as a directory containing:
- `predict.py` defining `predict(input_path: str, inputs: dict) -> dict`, called once per input
  {"(the corpus directory, with inputs={'queries': [...]})" if ot == "retrieval" else "file"}.
  Return exactly: `{OUTPUT_FORMATS[ot]}`
  Labels must come from: {spec.output.labels}.
- `requirements.txt` (optional) with pinned extra packages; `setup.sh` (optional) for any other setup such as
  downloading weights. Both run once, with network, before scoring. Scoring itself runs WITHOUT network, so
  everything predict() needs must be on disk after setup.
- `NOTES.md`: approach, the hypothesis of the latest change, known weaknesses.
- Load models once at import time or lazily into a module-level cache, not on every call.
- Paths inside predict.py must be relative to `Path(__file__).parent`.
Deployment target: {spec.constraints.deploy_target.value}. Latency limit:
{spec.constraints.max_latency_per_minute_video_s or 'none'} s per minute of video. Cost limit:
{spec.constraints.max_cost_per_hour_video_usd or 'none'} USD per hour of video.
"""


# ---------------------------------------------------------------------------------------------- dev / test split
def _split_key(item: EvalItem) -> str:
    return hashlib.sha256((item.media_hash + item.item_id).encode()).hexdigest()


def split_eval_set(es: EvalSet, dev_fraction: float = 0.4) -> tuple[EvalSet, EvalSet]:
    """Deterministic, stratified dev/test split of a frozen eval set.

    The dev split (labels included) is shown to agents for error analysis; the test split is hidden and only
    used by the platform to rank submissions and pick the winner. Retrieval sets (one corpus item) are split by
    query instead of by item.
    """
    items = es.active_items()
    if es.output_type == "retrieval" and len(items) == 1:
        it = items[0]
        qs = sorted(it.labels.get("queries", []), key=lambda q: hashlib.sha256(q["query"].encode()).hexdigest())
        n_dev = max(1, round(len(qs) * dev_fraction))
        mk = [
            it.model_copy(update={"item_id": f"{it.item_id}_{name}", "labels": {"queries": sub},
                                  "inputs": {**it.inputs, "queries": [q["query"] for q in sub]}})
            for name, sub in (("dev", qs[:n_dev]), ("test", qs[n_dev:] or qs[:n_dev]))
        ]
        return (es.model_copy(update={"items": [mk[0]]}), es.model_copy(update={"items": [mk[1]]}))
    by_stratum: dict[str, list[EvalItem]] = defaultdict(list)
    for it in items:
        by_stratum[it.stratum].append(it)
    dev: list[EvalItem] = []
    test: list[EvalItem] = []
    for k in sorted(by_stratum):
        group = sorted(by_stratum[k], key=_split_key)
        n_dev = round(len(group) * dev_fraction)
        if len(group) >= 2:
            n_dev = min(max(n_dev, 1), len(group) - 1)
        dev += group[:n_dev]
        test += group[n_dev:]
    if not dev or not test:  # tiny sets: both splits see everything (reported as a warning by the caller)
        dev = test = items
    return es.model_copy(update={"items": dev}), es.model_copy(update={"items": test})
