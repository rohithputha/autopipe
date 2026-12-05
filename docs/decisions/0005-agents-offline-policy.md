# 0005 — Agents: Claude tool loop with a deterministic offline policy

Status: accepted

Each agent (`prompt.md`, `tools.py`, `agent.py`, `schemas.py`) runs a Claude tool-use loop that ends in a `submit`
tool whose input is validated against the agent's Pydantic output schema. When Claude is unavailable (no credentials,
`AUTOPIPE_OFFLINE=1`, or `AUTOPIPE_AGENT_MODE=offline`), or the LLM output fails validation, the agent falls back to
a deterministic policy that implements the same contract (heuristic spec drafting, the candidate templates per output
type, and the tweak catalogue for experiments).
Both paths go through the same validators, such as `validate_manifest` and the candidate checks. The mode used is
recorded in the run and in the report. Tests always use the offline policy.
