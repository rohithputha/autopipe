"""Shared agent plumbing.

Each agent is a module with `prompt.md`, `tools.py`, `agent.py` and `schemas.py`. When Claude is
available (SDK + credentials, and AUTOPIPE_OFFLINE != 1) the agent runs an LLM tool loop and returns
a typed output; otherwise it falls back to a deterministic offline policy that produces the same
typed output. Both paths go through the same validation, and the mode is recorded.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from autopipe.llm import ClaudeClient

log = logging.getLogger("autopipe.agents")


def load_prompt(agent_file: str) -> str:
    return (Path(agent_file).with_name("prompt.md")).read_text()


def llm_enabled() -> bool:
    if os.environ.get("AUTOPIPE_AGENT_MODE") == "offline":
        return False
    return ClaudeClient.available()


def agent_client(effort: str = "high") -> ClaudeClient:
    return ClaudeClient(effort=effort)
