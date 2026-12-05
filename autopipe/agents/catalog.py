"""What agents may use: registered blocks and available registry models, plus pipeline validation."""

from __future__ import annotations

import copy
import json
from typing import Any

from autopipe.blocks.base import BLOCKS, get_block
from autopipe.contracts import PipelineManifest
from autopipe.pipelines.runtime import validate
from autopipe.registry import ModelEntry, ModelRegistry

FINETUNED_PLACEHOLDER = "registry://$FINETUNED"
TIER_RANK = {"weak": 0, "standard": 1, "strong": 2}


def block_catalog() -> list[dict[str, Any]]:
    get_block("detector")  # import side effect: registers all blocks
    out = []
    for name, cls in sorted(BLOCKS.items()):
        if name.startswith("debug_"):
            continue
        out.append({"type": name, "description": cls.description, "inputs": cls.inputs,
                    "optional_inputs": sorted(cls.optional_inputs), "outputs": cls.outputs,
                    "params_schema": cls.Params.model_json_schema()})
    return out


def model_catalog(reg: ModelRegistry, task: str | None = None) -> list[dict[str, Any]]:
    out = []
    for e in reg.list(task):
        ok, why = e.available()
        out.append({"uri": e.uri, "task": e.task, "tier": e.tier, "simulated": e.simulated, "classes": e.classes,
                    "description": e.description.strip(), "latency_s_per_call": e.latency_s_per_call,
                    "usd_per_call": e.usd_per_call, "available": ok, "unavailable_reason": why})
    return out


def detector_supports(e: ModelEntry, classes: list[str]) -> bool:
    if e.backend == "motion_fg":
        return True  # open vocabulary
    if e.backend == "ultralytics":
        cmap = e.params.get("class_map", {})
        return all(c in cmap.values() for c in classes)
    if e.backend == "color_seg":
        return all(c in e.params.get("prototypes", {}) for c in classes)
    return all(c in e.classes for c in classes) if e.classes else False


def pick_model(reg: ModelRegistry, task: str, tier: str | None = None, prefer: str = "strongest",
               classes: list[str] | None = None, exclude_backends: tuple[str, ...] = ()) -> ModelEntry | None:
    cands = []
    for e in reg.list(task, available_only=True):
        if e.backend in exclude_backends or e.backend == "blob_head":
            continue
        if task == "detector" and classes is not None and not detector_supports(e, classes):
            continue
        if tier and e.tier != tier:
            continue
        cands.append(e)
    if not cands:
        return None
    # prefer real models over simulators at equal tier
    key = (lambda e: (TIER_RANK.get(e.tier, 1), not e.simulated)) if prefer == "strongest" else \
        (lambda e: (-TIER_RANK.get(e.tier, 1), not e.simulated))
    return max(cands, key=key)


def substitute(manifest: dict[str, Any], placeholder: str, value: str) -> dict[str, Any]:
    m = copy.deepcopy(manifest)
    for b in m.get("blocks", []):
        for k, v in list(b.get("params", {}).items()):
            if v == placeholder:
                b["params"][k] = value
    return m


def validate_manifest(manifest: dict[str, Any], reg: ModelRegistry, allow_placeholder: bool = True) -> list[str]:
    """Return a list of problems (empty if the pipeline is valid and all its models exist)."""
    problems: list[str] = []
    m = manifest
    if allow_placeholder:
        m = substitute(manifest, FINETUNED_PLACEHOLDER, "registry://det-openvocab-sim")
    try:
        pm = PipelineManifest.model_validate(m)
        validate(pm)
    except Exception as e:
        return [str(e)]
    for b in pm.blocks:
        model = b.params.get("model")
        if isinstance(model, str) and model.startswith("registry://"):
            try:
                entry = reg.resolve(model)
                ok, why = entry.available()
                if not ok:
                    problems.append(f"block {b.id}: model {model} unavailable ({why})")
            except KeyError as err:
                problems.append(str(err))
    return problems


def latency_per_minute(manifest: dict[str, Any], reg: ModelRegistry, target: str) -> float:
    """Rough deploy-latency estimate (s per video-minute) from sampler fps and per-call model latency."""
    fps = 1.0
    total = 0.0
    for b in manifest.get("blocks", []):
        if b["type"] == "frame_sampler":
            fps = float(b.get("params", {}).get("fps", 2.0))
    for b in manifest.get("blocks", []):
        model = b.get("params", {}).get("model")
        if isinstance(model, str) and model.startswith("registry://") and "$" not in model:
            try:
                e = reg.resolve(model)
            except KeyError:
                continue
            if b["type"] in ("detector", "vlm_classifier"):
                total += e.latency_on(target) * fps * 60
    return total


def dumps(x: Any) -> str:
    return json.dumps(x, indent=1, default=str)
