"""M2: eval sets are versioned, write-once, and train/eval overlap fails loudly."""

from __future__ import annotations

import json
import shutil

import pytest

from autopipe.evals.versioning import (
    EvalFrozenError,
    EvalItem,
    EvalLeakageError,
    EvalSet,
    EvalStore,
    assert_no_overlap,
    media_content_hash,
)

from .conftest import FIXTURES


def _es(tmp_path):
    clip = tmp_path / "eval_clip.mp4"
    shutil.copy(FIXTURES / "forklift_10s.mp4", clip)
    item = EvalItem(item_id="c1", media=str(clip), media_hash=media_content_hash(clip), labels={"events": []})
    return EvalSet(task_id="tsk_test", output_type="temporal_events", items=[item]), clip


def test_planted_duplicate_fails_loudly(tmp_path):
    es, clip = _es(tmp_path)
    renamed = tmp_path / "train" / "totally_different_name.mp4"
    renamed.parent.mkdir()
    shutil.copy(clip, renamed)  # same bytes, different path: must still be caught by hash
    with pytest.raises(EvalLeakageError, match="overlap"):
        assert_no_overlap([media_content_hash(renamed)], es)
    assert_no_overlap([media_content_hash(FIXTURES / "grasp_episode.mp4")], es)  # no overlap: fine


def test_auto_label_refuses_eval_media(tmp_path):
    from autopipe.blocks.training import auto_label
    from autopipe.registry import ModelRegistry

    es, clip = _es(tmp_path)
    with pytest.raises(EvalLeakageError):
        auto_label([str(clip)], "registry://det-large-sim@v1", ["person", "forklift"], tmp_path / "al.jsonl",
                   ModelRegistry.default(), exclude=es)


def test_freeze_is_versioned_and_write_once(tmp_path):
    store = EvalStore(tmp_path / "evals")
    es, _ = _es(tmp_path)
    v1 = store.freeze(es)
    assert v1.version == 1 and v1.content_hash
    assert store.freeze(es).version == 1  # identical content -> same version
    es2 = es.model_copy(deep=True)
    es2.items[0].labels = {"events": [{"start_s": 1, "end_s": 2, "label": "x"}]}
    assert store.freeze(es2).version == 2
    path = store.root / "tsk_test" / "eval_v1.json"
    data = json.loads(path.read_text())
    data["items"][0]["labels"] = {"events": [{"start_s": 0, "end_s": 9, "label": "x"}]}
    path.chmod(0o644)
    path.write_text(json.dumps(data))
    with pytest.raises(EvalFrozenError):
        store.load("tsk_test", 1)
