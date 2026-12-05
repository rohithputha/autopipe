"""DAG runtime: validate a PipelineManifest, then execute it locally."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from autopipe.blocks.base import Block, CostMeter, RunContext, get_block
from autopipe.contracts.manifest import PipelineManifest
from autopipe.pipelines.types import PORT_TYPES

# Port types the runtime can bind from the pipeline's own inputs.
PIPELINE_INPUT_TYPES = {"media"}
EXTRA_INPUT_TYPES = {"queries"}


class PipelineValidationError(ValueError):
    pass


@dataclass
class Binding:
    """Where a block input comes from: another block's output, or a pipeline input."""

    port: str
    source_block: str | None  # None => pipeline input
    source_port: str


@dataclass
class ValidatedPipeline:
    manifest: PipelineManifest
    order: list[str]
    bindings: dict[str, list[Binding]]
    classes: dict[str, type[Block]]
    output_types: dict[str, str] = field(default_factory=dict)


def validate(manifest: PipelineManifest) -> ValidatedPipeline:
    """Type-check connections, resolve implicit inputs and compute a topological order."""
    errors: list[str] = []
    classes: dict[str, type[Block]] = {}
    for b in manifest.blocks:
        try:
            cls = get_block(b.type)
        except KeyError as e:
            errors.append(str(e))
            continue
        classes[b.id] = cls
        try:
            cls.Params.model_validate(b.params)
        except Exception as e:  # pydantic ValidationError
            errors.append(f"block {b.id} ({b.type}): bad params: {e}")
    if errors:
        raise PipelineValidationError("; ".join(errors))

    bindings: dict[str, list[Binding]] = {}
    deps: dict[str, set[str]] = {b.id: set() for b in manifest.blocks}
    for b in manifest.blocks:
        cls = classes[b.id]
        bound: dict[str, Binding] = {}
        for ref in b.inputs:
            src_id, src_port = ref.split(".", 1)
            if src_id not in classes:
                errors.append(f"block {b.id}: input {ref!r} references unknown block {src_id!r}")
                continue
            src_cls = classes[src_id]
            if src_port not in src_cls.outputs:
                errors.append(
                    f"block {b.id}: {src_id} ({src_cls.type_name}) has no output {src_port!r}; "
                    f"outputs are {sorted(src_cls.outputs)}"
                )
                continue
            src_type = src_cls.outputs[src_port]
            candidates = [p for p, t in cls.inputs.items() if t == src_type and p not in bound]
            if not candidates:
                errors.append(
                    f"block {b.id} ({cls.type_name}): no free input port accepts type {src_type!r} from {ref}; "
                    f"inputs are {cls.inputs}"
                )
                continue
            bound[candidates[0]] = Binding(candidates[0], src_id, src_port)
            deps[b.id].add(src_id)
        for port, ptype in cls.inputs.items():
            if port in bound:
                continue
            if ptype in PIPELINE_INPUT_TYPES:
                bound[port] = Binding(port, None, "media")
            elif ptype == "video":
                bound[port] = Binding(port, None, "video")  # implicit decode of the pipeline input
            elif ptype in EXTRA_INPUT_TYPES:
                bound[port] = Binding(port, None, ptype)
            elif port not in cls.optional_inputs:
                errors.append(f"block {b.id} ({cls.type_name}): required input {port!r} ({ptype}) is not connected")
        bindings[b.id] = list(bound.values())

    # topological order (Kahn), stable w.r.t. manifest order
    order: list[str] = []
    remaining = {k: set(v) for k, v in deps.items()}
    while remaining:
        ready = [b.id for b in manifest.blocks if b.id in remaining and not remaining[b.id]]
        if not ready:
            errors.append(f"cycle detected among blocks {sorted(remaining)}")
            break
        for r in ready:
            order.append(r)
            del remaining[r]
            for v in remaining.values():
                v.discard(r)

    output_types: dict[str, str] = {}
    for ref in manifest.outputs:
        if "." not in ref:
            errors.append(f"output {ref!r} must look like '<block_id>.<port>'")
            continue
        bid, port = ref.split(".", 1)
        if bid not in classes or port not in classes[bid].outputs:
            errors.append(f"pipeline output {ref!r} does not exist")
            continue
        output_types[ref] = classes[bid].outputs[port]
    if errors:
        raise PipelineValidationError("; ".join(errors))
    return ValidatedPipeline(manifest, order, bindings, classes, output_types)


@dataclass
class PipelineResult:
    outputs: dict[str, Any]
    output_types: dict[str, str]
    cost: CostMeter


def run_pipeline(
    manifest: PipelineManifest,
    input_path: str | Path,
    registry: Any | None = None,
    deploy_target: str = "cpu",
    seed: int = 0,
    workdir: str | Path | None = None,
    extra_inputs: dict[str, Any] | None = None,
) -> PipelineResult:
    from autopipe.blocks.ingest import decode_video
    from autopipe.registry import ModelRegistry

    vp = validate(manifest)
    ctx = RunContext(
        registry=registry or ModelRegistry.default(),
        deploy_target=deploy_target,
        seed=seed,
        workdir=Path(workdir or "."),
        input_path=str(input_path),
        extra=dict(extra_inputs or {}),
    )
    t0 = time.perf_counter()
    values: dict[tuple[str, str], Any] = {}
    pipeline_inputs: dict[str, Any] = {"media": str(input_path), **ctx.extra}
    for bid in vp.order:
        spec = next(b for b in manifest.blocks if b.id == bid)
        block = vp.classes[bid](bid, spec.params, ctx)
        kwargs: dict[str, Any] = {}
        for bnd in vp.bindings[bid]:
            if bnd.source_block is None:
                if bnd.source_port == "video":
                    if "video" not in pipeline_inputs:
                        pipeline_inputs["video"] = decode_video(str(input_path))
                    kwargs[bnd.port] = pipeline_inputs["video"]
                else:
                    if bnd.source_port not in pipeline_inputs:
                        raise PipelineValidationError(f"pipeline input {bnd.source_port!r} was not provided")
                    kwargs[bnd.port] = pipeline_inputs[bnd.source_port]
            else:
                kwargs[bnd.port] = values[(bnd.source_block, bnd.source_port)]
        out = block(**kwargs)
        for port, val in out.items():
            values[(bid, port)] = val
    ctx.cost.wall_s = time.perf_counter() - t0
    outputs = {ref: values[tuple(ref.split(".", 1))] for ref in manifest.outputs}  # type: ignore[index]
    return PipelineResult(outputs, vp.output_types, ctx.cost)


def describe_ports() -> dict[str, str]:
    return dict(PORT_TYPES)
