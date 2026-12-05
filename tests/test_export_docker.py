"""M7: build the exported image, run it on a fixture, and get the same outputs as at export time."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
import urllib.request

import pytest

from autopipe.contracts import ExperimentRecord, ExperimentStatus, PipelineManifest, TaskSpec
from autopipe.packager import build_image, export_pipeline
from autopipe.registry import ModelRegistry

from .conftest import EXAMPLES, FIXTURES


def _docker_ok() -> bool:
    if not shutil.which("docker"):
        return False
    return subprocess.run(["docker", "info"], capture_output=True).returncode == 0


def _export(tmp_path):
    ex = EXAMPLES / "forklift_proximity"
    m = PipelineManifest.from_yaml(ex / "pipeline.yaml")
    spec = TaskSpec.from_yaml(ex / "task_spec.yaml")
    rec = ExperimentRecord(id="exp_test", run_id="run_test", candidate_id="reference", config_json={},
                           code_hash="x", data_version="d", eval_version="e", seed=0,
                           status=ExperimentStatus.succeeded, metrics_json={"primary": 1.0})
    sample = tmp_path / "in" / "forklift_10s.mp4"
    sample.parent.mkdir()
    shutil.copy(FIXTURES / "forklift_10s.mp4", sample)
    shutil.copy(FIXTURES / "forklift_10s.calib.json", sample.parent)
    return export_pipeline(m, spec, rec, ModelRegistry.default(), tmp_path / "export", str(sample),
                           build_wheel=True), sample


def _strip(o: dict) -> dict:
    return {k: v for k, v in o.items() if k not in ("cost",)}


@pytest.mark.docker
@pytest.mark.slow
@pytest.mark.skipif(not _docker_ok(), reason="docker daemon not available")
def test_exported_image_reproduces_outputs(tmp_path):
    export, sample = _export(tmp_path)
    expected = json.loads((export / "expected" / "outputs.json").read_text())
    tag = build_image(export, "autopipe-test-export:latest")

    # batch CLI inside the container
    proc = subprocess.run(["docker", "run", "--rm", "--network", "none", "-v", f"{sample.parent}:/data:ro", tag,
                           "run", "/app/pipeline.yaml", "--input", "/data/forklift_10s.mp4"],
                          capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    got = json.loads(proc.stdout)
    assert _strip(got) == _strip({"pipeline_id": got["pipeline_id"], **expected})

    # HTTP API
    cid = subprocess.run(["docker", "run", "-d", "--rm", "-p", "18080:8080", tag], capture_output=True,
                         text=True).stdout.strip()
    try:
        for _ in range(60):
            try:
                urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=1)
                break
            except Exception:
                time.sleep(0.5)
        import httpx

        files = [("file", ("forklift_10s.mp4", sample.read_bytes(), "video/mp4")),
                 ("sidecar", ("forklift_10s.calib.json", (sample.parent / "forklift_10s.calib.json").read_bytes(),
                              "application/json"))]
        r = httpx.post("http://127.0.0.1:18080/process", files=files, timeout=120)
        assert r.status_code == 200, r.text
        assert r.json()["events"] == expected["events"]
    finally:
        subprocess.run(["docker", "rm", "-f", cid], capture_output=True)


def test_export_layout_without_docker(tmp_path):
    export, _ = _export(tmp_path)
    for f in ("pipeline.yaml", "registry.yaml", "manifest.json", "Dockerfile", "README.md", "task_spec.yaml",
              "expected/outputs.json"):
        assert (export / f).exists(), f
    assert list((export / "wheels").glob("autopipe-*.whl"))
    pinned = PipelineManifest.from_yaml(export / "pipeline.yaml")
    assert all("@" in b.params["model"] for b in pinned.blocks if "model" in b.params)  # versions pinned
