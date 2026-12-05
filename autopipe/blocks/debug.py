"""Test utilities. Not for production pipelines."""

from __future__ import annotations

import time
from typing import Any

from autopipe.blocks.base import Block, BlockParams, register_block


class SleepParams(BlockParams):
    seconds: float = 1.0


@register_block
class DebugSleep(Block):
    type_name = "debug_sleep"
    description = "TEST ONLY: pass frames through after sleeping (used to exercise budget enforcement)."
    inputs = {"frames": "frames"}
    outputs = {"frames": "frames"}
    Params = SleepParams

    def run(self, frames: list[Any]) -> dict[str, Any]:
        time.sleep(self.params.seconds)  # type: ignore[attr-defined]
        return {"frames": frames}
