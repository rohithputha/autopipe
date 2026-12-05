"""Eval-set versioning: content-hashed, immutable `eval_vN` snapshots plus train/eval leakage checks."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from autopipe.media import file_hash, media_kind


class LabelStatus(StrEnum):
    pending = "pending"  # auto-labelled, not reviewed
    accepted = "accepted"  # human accepted the auto label
    fixed = "fixed"  # human corrected it
    rejected = "rejected"  # item excluded from the eval set
    provided = "provided"  # label came with the user's upload


class EvalItem(BaseModel):
    item_id: str
    media: str  # absolute path (file or corpus directory)
    media_hash: str
    labels: dict[str, Any] = Field(default_factory=dict)
    auto_labels: dict[str, Any] | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)  # extra pipeline inputs (e.g. retrieval queries)
    stratum: str = "default"
    status: LabelStatus = LabelStatus.pending
    needs_review: bool = False  # part of the Gate-1 human sample


class EvalSet(BaseModel):
    task_id: str
    output_type: str
    version: int | None = None  # None while draft
    items: list[EvalItem]
    content_hash: str = ""
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    agreement: float | None = None
    notes: list[str] = Field(default_factory=list)

    @property
    def name(self) -> str:
        return f"eval_v{self.version}" if self.version else "eval_draft"

    def active_items(self) -> list[EvalItem]:
        return [i for i in self.items if i.status != LabelStatus.rejected]

    def compute_hash(self) -> str:
        payload = [
            {"media_hash": i.media_hash, "labels": i.labels, "inputs": i.inputs}
            for i in sorted(self.active_items(), key=lambda i: i.media_hash + i.item_id)
        ]
        return hashlib.sha256(json.dumps({"type": self.output_type, "items": payload}, sort_keys=True).encode()
                              ).hexdigest()

    def media_hashes(self) -> set[str]:
        return {i.media_hash for i in self.active_items()}


class EvalFrozenError(RuntimeError):
    pass


class EvalLeakageError(RuntimeError):
    """Training data overlaps the frozen eval set."""


def media_content_hash(path: str | Path) -> str:
    p = Path(path)
    if p.is_dir():
        hs = sorted(file_hash(x) for x in p.iterdir() if x.is_file() and media_kind(x) != "other")
        return hashlib.sha256("".join(hs).encode()).hexdigest()
    return file_hash(p)


class EvalStore:
    """Filesystem layout: <root>/<task_id>/{draft.json, eval_v1.json, ...}. Versions are write-once."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def _dir(self, task_id: str) -> Path:
        d = self.root / task_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save_draft(self, es: EvalSet) -> Path:
        if es.version is not None:
            raise EvalFrozenError(f"{es.name} is frozen; drafts cannot overwrite it")
        p = self._dir(es.task_id) / "draft.json"
        p.write_text(es.model_dump_json(indent=2))
        return p

    def load_draft(self, task_id: str) -> EvalSet:
        return EvalSet.model_validate_json((self._dir(task_id) / "draft.json").read_text())

    def versions(self, task_id: str) -> list[int]:
        return sorted(int(p.stem.split("_v")[1]) for p in self._dir(task_id).glob("eval_v*.json"))

    def freeze(self, es: EvalSet) -> EvalSet:
        """Freeze a draft as the next eval_vN. Identical content re-uses the existing version."""
        h = es.compute_hash()
        for v in self.versions(es.task_id):
            existing = self.load(es.task_id, v)
            if existing.content_hash == h:
                return existing
        version = (self.versions(es.task_id) or [0])[-1] + 1
        frozen = es.model_copy(update={"version": version, "content_hash": h,
                                       "items": [i for i in es.items if i.status != LabelStatus.rejected]})
        path = self._dir(es.task_id) / f"eval_v{version}.json"
        if path.exists():
            raise EvalFrozenError(f"{path} already exists")
        path.write_text(frozen.model_dump_json(indent=2))
        path.chmod(0o444)
        return frozen

    def load(self, task_id: str, version: int) -> EvalSet:
        es = EvalSet.model_validate_json((self._dir(task_id) / f"eval_v{version}.json").read_text())
        if es.compute_hash() != es.content_hash:
            raise EvalFrozenError(f"eval_v{version} for {task_id} was modified after freezing (hash mismatch)")
        return es


def assert_no_overlap(train_hashes: Iterable[str], eval_set: EvalSet) -> None:
    """Fail loudly if any training media is also in the eval set (SPEC section 7)."""
    dupes = set(train_hashes) & eval_set.media_hashes()
    if dupes:
        names = [i.media for i in eval_set.active_items() if i.media_hash in dupes]
        raise EvalLeakageError(
            f"{len(dupes)} training item(s) overlap {eval_set.name} of {eval_set.task_id}: {names[:5]}"
        )
