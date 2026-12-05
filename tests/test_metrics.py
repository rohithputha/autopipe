"""M2: metric implementations against hand-computed fixtures (tests/fixtures/metrics_cases.json)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from autopipe.evals.metrics import compute_metrics
from autopipe.evals.metrics.classification import classification_metrics
from autopipe.evals.metrics.detection import detection_map
from autopipe.evals.metrics.extraction import judge_f1, overlap_judge
from autopipe.evals.metrics.retrieval import recall_at_k
from autopipe.evals.metrics.temporal import event_f1, temporal_iou

CASES = json.loads((Path(__file__).parent / "fixtures" / "metrics_cases.json").read_text())


def test_temporal_iou():
    assert temporal_iou({"start_s": 0, "end_s": 2}, {"start_s": 1, "end_s": 3}) == pytest.approx(1 / 3)
    assert temporal_iou({"start_s": 0, "end_s": 1}, {"start_s": 2, "end_s": 3}) == 0.0


def test_event_f1_fixture():
    c = CASES["temporal"]
    m = event_f1(c["preds"], c["gts"], 0.5)
    for k, v in c["expected"].items():
        assert m[k] == pytest.approx(v)


def test_event_f1_edge_cases():
    assert event_f1([[]], [[]])["f1"] == 1.0  # nothing to find, nothing found
    assert event_f1([[{"start_s": 0, "end_s": 1, "label": "x"}]], [[]])["f1"] == 0.0
    with pytest.raises(ValueError):
        event_f1([[]], [])


def test_event_f1_label_mismatch():
    p = [[{"start_s": 0, "end_s": 1, "label": "x"}]]
    g = [[{"start_s": 0, "end_s": 1, "label": "y"}]]
    assert event_f1(p, g)["f1"] == 0.0
    assert event_f1(p, g, match_labels=False)["f1"] == 1.0


def test_detection_map_fixture():
    c = CASES["detection"]
    assert detection_map(c["preds"], c["gts"])["map"] == pytest.approx(c["expected_map"])


def test_detection_map_perfect():
    g = [[{"label": "g", "x1": 0, "y1": 0, "x2": 10, "y2": 10}]]
    p = [[{**g[0][0], "score": 1.0}]]
    assert detection_map(p, g)["map"] == pytest.approx(1.0)


def test_classification_and_time_error():
    m = classification_metrics(["success", "failure", "failure"], ["success", "failure", "success"],
                               [None, 4.0, 1.0], [None, 5.0, None])
    assert m["accuracy"] == pytest.approx(2 / 3)
    assert m["mean_time_error"] == pytest.approx(1.0)
    assert 0 < m["macro_f1"] < 1


def test_recall_at_k():
    refs = [{"query": "red", "relevant": [{"video": "a.mp4", "start_s": 0, "end_s": 2}]},
            {"query": "blue", "relevant": [{"video": "b.mp4", "start_s": 4, "end_s": 6}]}]
    results = [{"query": "red", "hits": [{"video": "a.mp4", "start_s": 0, "end_s": 2}]},
               {"query": "blue", "hits": [{"video": "a.mp4", "start_s": 0, "end_s": 2}]}]
    m = recall_at_k(results, refs, k=5)
    assert m["recall@5"] == pytest.approx(0.5)
    assert m["mrr"] == pytest.approx(0.5)


def test_judge_f1_overlap_judge():
    refs = [[{"text": "Alice will send the budget report by Friday"}]]
    preds = [[{"text": "alice will send budget report friday"}, {"text": "the weather was nice"}]]
    m = judge_f1(preds, refs, overlap_judge())
    assert m["recall"] == 1.0 and m["precision"] == 0.5


def test_compute_metrics_sets_primary():
    c = CASES["temporal"]
    m = compute_metrics("event_f1@iou0.5", "temporal_events", [{"events": p} for p in c["preds"]],
                        [{"events": g} for g in c["gts"]])
    assert m["primary"] == pytest.approx(0.5)
