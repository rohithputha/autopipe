"""Regenerate autopipe/blocks/README.md from the block registry: `python scripts/gen_blocks_readme.py`."""

from __future__ import annotations

from pathlib import Path

import autopipe.blocks  # noqa: F401  (registers every block)
from autopipe.blocks.base import BLOCKS

HEADER = """# Building-block library

Every block is a typed node in `pipeline.yaml`. Ports are typed (see `autopipe/pipelines/types.py`); the runtime
wires inputs by `block.port` references and checks port types before running. Unbound `media` inputs bind to the
pipeline input, unbound `video` inputs get an implicit decoder. Model choices come from the registry
(`registry://name@version`), never from block code. Params are Pydantic models with `extra=forbid`.

Adding a block: subclass `Block`, declare `inputs` / `outputs` / `Params`, decorate with `@register_block`, add a
unit test and fixture under `tests/`, then regenerate this file with `python scripts/gen_blocks_readme.py`.

| type | inputs (`?` = optional) | outputs | params | what it does |
|---|---|---|---|---|
"""

FOOTER = """
## Model backends

Detector backends live in `backends/detectors.py`: `color_seg`, `motion_fg`, `blob_head` (fine-tuned heads),
`shelf_gaps`, `dark_regions`, `ultralytics`. Registry entries marked `simulated: true` are classical-CV stand-ins so
the platform runs offline and deterministically (decision 0002). Real backends (Claude VLM / captioner / extractor /
judge, YOLO, faster-whisper) are registered next to them and become available when their requirements are met.

## Rule expressions (`rule_engine`)

A small sandboxed expression language, parsed with `ast` with a whitelist of node types. Bare names are class
labels. Functions: `distance(a, b)` (ground-plane metres when a homography is connected, else pixels),
`pixel_distance`, `near(a, b, k)` (foot points closer than k x box height), `present(a)`, `count(a)`, `x(a)`, `y(a)`
(normalised centre), `height(a)`, `width(a)`, `overlap(a, b)`, `rise(a)` (how far `a` rose above its lowest point so
far), `abs`, `min`, `max`. Example: `distance(person, forklift) < 2.0`.
"""


def main() -> None:
    rows = []
    for name in sorted(BLOCKS):
        b = BLOCKS[name]
        ins = ", ".join(f"{k}{'?' if k in b.optional_inputs else ''}:{v}" for k, v in b.inputs.items())
        outs = ", ".join(f"{k}:{v}" for k, v in b.outputs.items())
        params = ", ".join(f"`{k}`" for k in b.Params.model_fields)
        rows.append(f"| `{name}` | {ins} | {outs} | {params} | {(b.description or '').strip()} |")
    out = Path(__file__).resolve().parents[1] / "autopipe" / "blocks" / "README.md"
    out.write_text(HEADER + "\n".join(rows) + "\n" + FOOTER)
    print(f"wrote {out} ({len(rows)} blocks)")


if __name__ == "__main__":
    main()
