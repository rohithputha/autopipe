"""Block base class, block registry and the per-run execution context."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict

log = logging.getLogger("autopipe.blocks")


class BlockParams(BaseModel):
    model_config = ConfigDict(extra="forbid")


@dataclass
class CostMeter:
    """Accumulates API spend, accelerator time and *estimated deploy latency* for one pipeline run.

    `deploy_latency_s` is the latency the pipeline would have on the task's deploy target,
    estimated from the registry's per-call latency figures. It is what constraint checks use,
    because CI hardware is not the deploy target.
    """

    api_usd: float = 0.0
    gpu_seconds: float = 0.0
    deploy_latency_s: float = 0.0
    wall_s: float = 0.0
    calls: dict[str, float] = field(default_factory=dict)
    per_block_s: dict[str, float] = field(default_factory=dict)

    def charge(self, model: str, n_calls: int = 1, usd_per_call: float = 0.0, latency_s_per_call: float = 0.0,
               gpu: bool = False) -> None:
        self.calls[model] = self.calls.get(model, 0) + n_calls
        self.api_usd += usd_per_call * n_calls
        self.deploy_latency_s += latency_s_per_call * n_calls
        if gpu:
            self.gpu_seconds += latency_s_per_call * n_calls

    def merge(self, other: CostMeter) -> None:
        self.api_usd += other.api_usd
        self.gpu_seconds += other.gpu_seconds
        self.deploy_latency_s += other.deploy_latency_s
        self.wall_s += other.wall_s
        for k, v in other.calls.items():
            self.calls[k] = self.calls.get(k, 0) + v
        for k, v in other.per_block_s.items():
            self.per_block_s[k] = self.per_block_s.get(k, 0.0) + v

    def as_dict(self) -> dict[str, Any]:
        return {
            "api_usd": round(self.api_usd, 6),
            "gpu_seconds": round(self.gpu_seconds, 4),
            "deploy_latency_s": round(self.deploy_latency_s, 4),
            "wall_s": round(self.wall_s, 4),
            "calls": dict(self.calls),
        }


@dataclass
class RunContext:
    registry: Any  # autopipe.registry.ModelRegistry (Any to avoid an import cycle)
    deploy_target: str = "cpu"
    seed: int = 0
    workdir: Path = field(default_factory=lambda: Path("."))
    cost: CostMeter = field(default_factory=CostMeter)
    input_path: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


class Block:
    """A typed pipeline step. Subclasses declare ports and a Params model and implement `run`."""

    type_name: ClassVar[str]
    inputs: ClassVar[dict[str, str]] = {}
    optional_inputs: ClassVar[set[str]] = set()
    outputs: ClassVar[dict[str, str]] = {}
    Params: ClassVar[type[BlockParams]] = BlockParams
    description: ClassVar[str] = ""

    def __init__(self, block_id: str, params: dict[str, Any], ctx: RunContext):
        self.id = block_id
        self.params = self.Params.model_validate(params)
        self.ctx = ctx

    def run(self, *args: Any, **inputs: Any) -> dict[str, Any]:  # pragma: no cover - abstract
        raise NotImplementedError

    def __call__(self, **inputs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = self.run(**inputs)
        dt = time.perf_counter() - t0
        self.ctx.cost.per_block_s[self.id] = self.ctx.cost.per_block_s.get(self.id, 0.0) + dt
        missing = set(self.outputs) - set(out)
        if missing:
            raise RuntimeError(f"block {self.id} ({self.type_name}) did not produce outputs {sorted(missing)}")
        return out


BLOCKS: dict[str, type[Block]] = {}


def register_block(cls: type[Block]) -> type[Block]:
    if cls.type_name in BLOCKS:
        raise ValueError(f"duplicate block type {cls.type_name}")
    BLOCKS[cls.type_name] = cls
    return cls


def get_block(type_name: str) -> type[Block]:
    import autopipe.blocks  # noqa: F401  (ensures all blocks are registered)

    try:
        return BLOCKS[type_name]
    except KeyError:
        raise KeyError(f"unknown block type {type_name!r}; known: {sorted(BLOCKS)}") from None
