"""Coding rule: every block has a README entry (and therefore a description)."""

from __future__ import annotations

from pathlib import Path

import autopipe.blocks  # noqa: F401
from autopipe.blocks.base import BLOCKS

README = Path(__file__).resolve().parents[1] / "autopipe" / "blocks" / "README.md"


def test_every_block_documented():
    text = README.read_text()
    missing = [n for n in BLOCKS if f"| `{n}` |" not in text]
    assert not missing, f"run scripts/gen_blocks_readme.py; missing: {missing}"
    assert all(b.description for b in BLOCKS.values())
