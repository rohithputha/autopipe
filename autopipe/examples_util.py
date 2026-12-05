"""Helpers for the end-to-end example tasks under examples/ (SPEC section 13)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from autopipe.contracts import PipelineManifest, TaskSpec
from autopipe.evals.versioning import EvalItem, EvalSet, LabelStatus, media_content_hash
from autopipe.media import media_kind

LABEL_KEYS = {
    "temporal_events": ("events",),
    "detection": ("boxes",),
    "classification": ("label", "time_s"),
    "retrieval": ("queries",),
    "extraction": ("items",),
}


def load_reference_labels(example_dir: str | Path) -> dict[str, Any]:
    return json.loads((Path(example_dir) / "labels" / "reference.json").read_text())


def strip_labels(output_type: str, labels: dict[str, Any]) -> dict[str, Any]:
    """Keep only the fields that the task's metric uses."""
    return {k: labels[k] for k in LABEL_KEYS[output_type] if k in labels}


def reference_eval_set(example_dir: str | Path, spec: TaskSpec) -> EvalSet:
    """An eval set straight from reference labels (used by CI min-score checks, not by runs)."""
    ex = Path(example_dir)
    refs = load_reference_labels(ex)
    data = ex / "data"
    ot = spec.output.type.value
    items = []
    if ot == "retrieval":
        corpus = refs["__corpus__"]
        items.append(EvalItem(item_id="corpus", media=str(data.resolve()), media_hash=media_content_hash(data),
                              labels={"queries": corpus["queries"]},
                              inputs={"queries": [q["query"] for q in corpus["queries"]]},
                              status=LabelStatus.provided))
    else:
        for f in sorted(data.iterdir()):
            if media_kind(f) in ("video", "image") and f.name in refs:
                items.append(EvalItem(item_id=f.stem, media=str(f.resolve()), media_hash=media_content_hash(f),
                                      labels=strip_labels(ot, refs[f.name]), status=LabelStatus.provided))
    return EvalSet(task_id=spec.task_id, output_type=ot, items=items)


def load_expected(example_dir: str | Path) -> dict[str, Any]:
    return yaml.safe_load((Path(example_dir) / "expected.yaml").read_text())


def load_example(example_dir: str | Path) -> tuple[TaskSpec, PipelineManifest | None]:
    ex = Path(example_dir)
    spec = TaskSpec.from_yaml(ex / "task_spec.yaml")
    pl = ex / "pipeline.yaml"
    return spec, PipelineManifest.from_yaml(pl) if pl.exists() else None
