"""M0: contracts validate; bad specs are rejected."""

from __future__ import annotations

import pytest
import yaml
from pydantic import ValidationError

from autopipe.cli import main
from autopipe.contracts import CandidateList, PipelineManifest, TaskSpec

from .conftest import EXAMPLES


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*/task_spec.yaml")), ids=lambda p: p.parent.name)
def test_example_task_specs_validate(path):
    spec = TaskSpec.from_yaml(path)
    assert spec.metric.min_acceptable > 0
    assert TaskSpec.model_validate(yaml.safe_load(spec.to_yaml())) == spec  # round trip


def test_cli_validate_examples(capsys):
    files = [str(p) for p in sorted(EXAMPLES.glob("*/task_spec.yaml")) + sorted(EXAMPLES.glob("*/pipeline.yaml"))]
    assert main(["validate", *files]) == 0
    assert capsys.readouterr().out.count("OK") == len(files)


def _spec() -> dict:
    return yaml.safe_load((EXAMPLES / "forklift_proximity" / "task_spec.yaml").read_text())


@pytest.mark.parametrize("mutate", [
    lambda s: s.update(task_id="no prefix"),
    lambda s: s["metric"].update(primary="vibes"),
    lambda s: s["budget"].update(gpu_hours=0),
    lambda s: s.update(unexpected_field=1),
    lambda s: s["output"].update(type="poetry"),
])
def test_bad_task_spec_rejected(mutate):
    s = _spec()
    mutate(s)
    with pytest.raises(ValidationError):
        TaskSpec.model_validate(s)


def test_cli_validate_fails_on_bad_file(tmp_path):
    s = _spec()
    s["metric"]["primary"] = "vibes"
    p = tmp_path / "bad.yaml"
    p.write_text(yaml.safe_dump(s))
    assert main(["validate", str(p)]) == 1


def test_manifest_hash_and_duplicates():
    m = PipelineManifest.from_yaml(EXAMPLES / "forklift_proximity" / "pipeline.yaml")
    assert m.content_hash() == PipelineManifest.model_validate(m.model_dump()).content_hash()
    d = m.model_dump()
    d["blocks"].append(d["blocks"][0])
    with pytest.raises(ValidationError):
        PipelineManifest.model_validate(d)


def test_candidate_list_roundtrip():
    from autopipe.agents.research_agent.agent import offline_research
    from autopipe.contracts.outputs import DataProfile
    from autopipe.registry import ModelRegistry

    spec = TaskSpec.from_yaml(EXAMPLES / "forklift_proximity" / "task_spec.yaml")
    prof = DataProfile(n_files=1, modalities={"video": 1}, total_duration_s=10, files=[])
    out = offline_research(spec, prof, ModelRegistry.default())
    cl = CandidateList(candidates=out.candidates)
    again = CandidateList.model_validate({"candidates": yaml.safe_load(cl.to_yaml())})
    assert [c.id for c in again.candidates] == [c.id for c in cl.candidates]
    assert any(c.family == "baseline" for c in cl.candidates)
