"""Packager: turn the winning pipeline into a deployable artifact.

Export layout:
    export/
      pipeline.yaml        pinned manifest (registry URIs with versions)
      registry.yaml        the registry entries the pipeline uses (weights paths relative to export/)
      models/              fine-tuned weights
      manifest.json        provenance: run, experiment, code hash, eval/data version, seed, metrics
      expected/            outputs of this pipeline on a sample input, recorded at export time
      wheels/              the autopipe wheel used to build the image
      Dockerfile           HTTP API (POST /process) + batch CLI
      README.md
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from autopipe.contracts import ExperimentRecord, PipelineManifest, TaskSpec
from autopipe.pipelines.runtime import run_pipeline
from autopipe.registry import ModelRegistry, parse_uri

TEMPLATES = Path(__file__).with_name("templates")
REPO_ROOT = Path(__file__).resolve().parents[2]


def pin_manifest(m: PipelineManifest, reg: ModelRegistry) -> tuple[PipelineManifest, list[Any]]:
    pinned = m.model_copy(deep=True)
    used = []
    for b in pinned.blocks:
        model = b.params.get("model")
        if isinstance(model, str) and model.startswith("registry://"):
            e = reg.resolve(model)
            b.params["model"] = e.uri
            used.append(e)
            # models the block loads indirectly (the VLM simulator's perception model)
            if "perception_model" in e.params or e.backend == "vlm_sim":
                used.append(reg.resolve(e.params.get("perception_model", "det-large-sim")))
    return pinned, used


def serialize_outputs(res: Any) -> dict[str, Any]:
    """JSON-serialisable view of pipeline outputs (same format as the HTTP API)."""
    from autopipe.evals.harness import result_to_prediction

    types = set(res.output_types.values())
    ot = ("temporal_events" if "events" in types else "detection" if "boxes" in types else
          "classification" if "outcome" in types else "retrieval" if "retrieval" in types else
          "extraction" if "items" in types else None)
    return result_to_prediction(ot, res) if ot else {"outputs": sorted(res.outputs)}


def export_pipeline(manifest: PipelineManifest, spec: TaskSpec, exp: ExperimentRecord, reg: ModelRegistry,
                    out_dir: str | Path, sample_input: str | None, extra: dict[str, Any] | None = None,
                    build_wheel: bool = True) -> Path:
    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    (out / "models").mkdir(parents=True)
    pinned, used = pin_manifest(manifest, reg)
    entries = []
    seen = set()
    for e in used:
        if e.uri in seen:
            continue
        seen.add(e.uri)
        d = e.model_dump(mode="json")
        if e.weights_uri and e.weights_uri.startswith("file://"):
            src = Path(e.weights_uri[7:])
            shutil.copy2(src, out / "models" / src.name)
            d["weights_uri"] = f"file://models/{src.name}"
        entries.append(d)
    (out / "pipeline.yaml").write_text(pinned.to_yaml())
    (out / "registry.yaml").write_text(yaml.safe_dump({"models": entries}, sort_keys=False))
    prov = {
        "pipeline_id": pinned.pipeline_id, "pipeline_hash": pinned.content_hash(), "task_id": spec.task_id,
        "run_id": exp.run_id, "experiment_id": exp.id, "candidate_id": exp.candidate_id, "code_hash": exp.code_hash,
        "data_version": exp.data_version, "eval_version": exp.eval_version, "seed": exp.seed,
        "metrics": {k: v for k, v in (exp.metrics_json or {}).items() if isinstance(v, (int, float))},
        "deploy_target": spec.constraints.deploy_target.value, "exported_at": datetime.now(UTC).isoformat(),
        **(extra or {}),
    }
    (out / "manifest.json").write_text(json.dumps(prov, indent=2))
    (out / "task_spec.yaml").write_text(spec.to_yaml())
    if sample_input:
        exp_dir = out / "expected"
        exp_dir.mkdir()
        sample = Path(sample_input)
        dst = exp_dir / sample.name
        if sample.is_file():
            shutil.copy2(sample, dst)
            for side in sample.parent.glob(sample.stem + ".*"):
                if side != sample and side.suffix in (".json", ".vtt"):
                    shutil.copy2(side, exp_dir / side.name)
        # run with the exported registry so the recorded outputs are exactly what the image will compute
        reg_export = ModelRegistry([*_load_entries(out / "registry.yaml"), *_builtin_entries()], None)
        res = run_pipeline(pinned, dst if sample.is_file() else sample, registry=reg_export,
                           deploy_target=spec.constraints.deploy_target.value)
        (exp_dir / "outputs.json").write_text(json.dumps(serialize_outputs(res), indent=2, default=str))
    from autopipe import SOURCE_URL, __version__
    from autopipe._frozen import FROZEN

    source = f"{SOURCE_URL}/archive/refs/tags/v{__version__}.tar.gz"
    for name in ("Dockerfile", "README.md"):
        tpl = (TEMPLATES / name).read_text()
        (out / name).write_text(tpl.replace("{{PIPELINE_ID}}", pinned.pipeline_id).replace("{{TITLE}}", spec.title)
                                .replace("{{AUTOPIPE_SOURCE}}", source))
    (out / "wheels").mkdir(exist_ok=True)
    if build_wheel and not FROZEN:  # the executable has no source tree to build from: the image installs `source`
        build_autopipe_wheel(out / "wheels")
    return out


def _load_entries(path: Path) -> list[Any]:
    from autopipe.registry import _load_file

    return _load_file(path)


def _builtin_entries() -> list[Any]:
    from autopipe.registry import BUILTIN, _load_file

    return _load_file(BUILTIN)


def build_autopipe_wheel(dest: Path, bundle_deps: bool = True) -> Path:
    """Build the autopipe wheel into `dest`; with `bundle_deps`, also download the runtime dependency wheels for
    the image's interpreter (CPython 3.12, manylinux) so `docker build` needs no network access."""
    whl = _build_wheel(dest)
    if bundle_deps:
        import platform

        arch = {"arm64": "aarch64"}.get(platform.machine(), platform.machine())
        plats = [f"--platform={p}_{arch}" for p in ("manylinux2014", "manylinux_2_17", "manylinux_2_28")]
        proc = subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--only-binary=:all:",
                               "--python-version=3.12", "--implementation=cp", *plats, "-d", str(dest), str(whl)],
                              capture_output=True, text=True)
        if proc.returncode != 0:  # the Dockerfile falls back to installing from an index
            (dest / "BUNDLE_FAILED.txt").write_text(proc.stderr[-3000:])
    return whl


def _build_wheel(dest: Path) -> Path:
    from autopipe._frozen import FROZEN

    if FROZEN:
        raise RuntimeError("the standalone executable cannot build AutoPipe wheels (or the docker runner image); "
                           "use a source checkout for that: pip install -e .")
    dest.mkdir(parents=True, exist_ok=True)
    base = [sys.executable, "-m", "pip", "wheel", "--no-deps", "-q", "-w", str(dest), str(REPO_ROOT)]
    proc = subprocess.run(base, capture_output=True, text=True)
    if proc.returncode != 0:  # offline machines: fall back to the installed build backend
        proc = subprocess.run(base[:5] + ["--no-build-isolation"] + base[5:], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"wheel build failed: {proc.stderr[-1000:]}")
    return next(dest.glob("autopipe-*.whl"))


def build_image(export_dir: str | Path, tag: str) -> str:
    proc = subprocess.run(["docker", "build", "-t", tag, str(export_dir)], capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"docker build failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-2000:]}")
    return tag


def build_runner_image(tag: str | None = None) -> str:
    """Build the job-runner image used by DockerBackend from Dockerfile.runner."""
    import tempfile

    from autopipe.runner.backends import RUNNER_IMAGE

    tag = tag or RUNNER_IMAGE
    with tempfile.TemporaryDirectory() as ctx:
        build_autopipe_wheel(Path(ctx) / "wheels")
        shutil.copy(REPO_ROOT / "Dockerfile.runner", Path(ctx) / "Dockerfile")
        return build_image(ctx, tag)


def image_tag(pipeline_id: str) -> str:
    name, _ = parse_uri(pipeline_id)
    return f"autopipe-{name.lower().replace('_', '-')}:latest"
