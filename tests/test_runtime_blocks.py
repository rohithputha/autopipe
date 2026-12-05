"""M1: the block runtime runs a pipeline.yaml on a fixture and matches its expected output."""

from __future__ import annotations

import json

import pytest

from autopipe.blocks.rules import RuleError, SceneObject, SceneState, compile_rule, evaluate
from autopipe.blocks.temporal import merge_events
from autopipe.cli import main
from autopipe.contracts import PipelineManifest
from autopipe.evals.metrics.temporal import temporal_iou
from autopipe.pipelines.runtime import PipelineValidationError, run_pipeline, validate
from autopipe.pipelines.types import Detection
from autopipe.registry import ModelRegistry

from .conftest import EXAMPLES, FIXTURES


def test_cli_run_forklift_fixture_matches_expected(tmp_path, capsys):
    out = tmp_path / "out.json"
    rc = main(["run", str(EXAMPLES / "forklift_proximity" / "pipeline.yaml"),
               "--input", str(FIXTURES / "forklift_10s.mp4"), "--out", str(out)])
    assert rc == 0
    got = json.loads(out.read_text())["events"]
    exp = json.loads((FIXTURES / "forklift_10s.expected.json").read_text())
    assert len(got) == len(exp["events"])
    for g, e in zip(got, exp["events"], strict=True):
        assert g["label"] == e["label"]
        assert abs(g["start_s"] - e["start_s"]) <= exp["tolerance_s"]
        assert abs(g["end_s"] - e["end_s"]) <= exp["tolerance_s"]
        assert temporal_iou(g, e) >= 0.5


def test_grasp_fixture():
    m = PipelineManifest.from_yaml(EXAMPLES / "robot_grasp_outcome" / "pipeline.yaml")
    res = run_pipeline(m, FIXTURES / "grasp_episode.mp4", ModelRegistry.default())
    exp = json.loads((FIXTURES / "grasp_episode.expected.json").read_text())
    out = res.outputs[m.outputs[0]]
    assert out.label == exp["label"]
    assert abs(out.time_s - exp["time_s"]) < 1.5


def test_shelf_fixture():
    from autopipe.evals.metrics.detection import detection_map
    from autopipe.packager import serialize_outputs

    m = PipelineManifest.from_yaml(EXAMPLES / "shelf_gap_detection" / "pipeline.yaml")
    res = serialize_outputs(run_pipeline(m, FIXTURES / "shelf.jpg", ModelRegistry.default()))
    exp = json.loads((FIXTURES / "shelf.expected.json").read_text())
    assert detection_map([res["boxes"]], [[{**b, "t": 0.0} for b in exp["boxes"]]])["map"] >= 0.9


def _manifest(blocks, outputs):
    return PipelineManifest.model_validate({"pipeline_id": "pl_t", "blocks": blocks, "outputs": outputs})


def test_validation_rejects_type_mismatch_and_cycles():
    with pytest.raises(PipelineValidationError):
        validate(_manifest([{"id": "m", "type": "temporal_merger", "params": {"label": "x"},
                             "inputs": ["s.frames"]},
                            {"id": "s", "type": "frame_sampler", "params": {"fps": 1}}], ["m.events"]))
    with pytest.raises(PipelineValidationError):
        validate(_manifest([{"id": "a", "type": "smoother", "inputs": ["b.hits"]},
                            {"id": "b", "type": "smoother", "inputs": ["a.hits"]}], ["a.hits"]))
    with pytest.raises(PipelineValidationError):
        validate(_manifest([{"id": "s", "type": "no_such_block"}], ["s.x"]))


def test_unknown_block_param_rejected():
    with pytest.raises(PipelineValidationError):
        validate(_manifest([{"id": "s", "type": "frame_sampler", "params": {"fps": 1, "typo": 2}}], ["s.frames"]))


def _state(objs, w=100, h=100):
    return SceneState(t=0.0, objects=[SceneObject(lbl, Detection(*box, label=lbl, score=1.0)) for lbl, box in objs],
                      width=w, height=h, history={})


def test_rule_engine_functions():
    s = _state([("person", (0, 0, 10, 10)), ("forklift", (20, 0, 30, 10))])
    assert evaluate(compile_rule("present(person) and count(forklift) == 1"), s)
    assert evaluate(compile_rule("pixel_distance(person, forklift) < 25"), s)
    assert not evaluate(compile_rule("near(person, forklift, 1.0)"), s)  # 20 px apart, box height 10
    assert evaluate(compile_rule("near(person, forklift, 3.0)"), s)


@pytest.mark.parametrize("expr", ["__import__('os')", "person.__class__", "open('x')", "[x for x in y]", "lambda: 1"])
def test_rule_engine_is_sandboxed(expr):
    with pytest.raises(RuleError):
        compile_rule(expr)


def test_merge_events_bridges_gaps_and_drops_short():
    ts = [i * 0.5 for i in range(20)]
    scores = [0.0] * 20
    for i in (2, 3, 4, 6, 7, 15):
        scores[i] = 1.0
    evs = merge_events(ts, scores, "x", 0.5, gap_s=1.0, min_len_s=0.6)  # gap between samples 2.0 and 3.0
    assert len(evs) == 1  # 2-4 and 6-7 bridged; single-frame 15 dropped
    assert evs[0].start_s == pytest.approx(1.0)
