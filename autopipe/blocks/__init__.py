"""Building-block library (SPEC section 6). Importing this package registers every block."""

from autopipe.blocks import debug, ingest, perception, reasoning, retrieval, temporal  # noqa: F401
from autopipe.blocks.base import BLOCKS, Block, BlockParams, RunContext, get_block, register_block

__all__ = ["BLOCKS", "Block", "BlockParams", "RunContext", "get_block", "register_block"]
