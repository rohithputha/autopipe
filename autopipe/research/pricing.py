"""Claude list prices, for metering agents that call the Messages API through AutoPipe's model proxy.

Managed Agents reports spend itself; a local harness (Hermes) does not, so AutoPipe estimates it from the token
usage in each response. These are list prices in USD per million tokens (input, output, cache read). Cache writes
cost 1.25x input for the 5-minute TTL and 2x for the 1-hour TTL. Batch, priority tier and regional surcharges are
not modelled: treat the result as an estimate, and the Console's usage page as the bill.
"""

from __future__ import annotations

from typing import Any

# model id prefix -> (input, output, cache read) USD per MTok
PRICES: dict[str, tuple[float, float, float]] = {
    "claude-fable-5-2": (8.0, 40.0, 0.20),
    "claude-mythos-5-2": (8.0, 40.0, 0.20),
    "claude-fable-5-1": (10.0, 50.0, 0.25),
    "claude-mythos-5-1": (10.0, 50.0, 0.25),
    "claude-fable-5": (10.0, 50.0, 1.0),
    "claude-mythos-5": (10.0, 50.0, 1.0),
    "claude-opus-5-5": (4.0, 20.0, 0.20),
    "claude-opus-5": (5.0, 25.0, 0.50),
    "claude-sonnet-5-5": (2.0, 10.0, 0.10),
}
HAIKU_5_5 = ((0.10, 0.50, 0.01), (0.50, 2.50, 0.05))  # prompt <= 100K tokens, above
UNKNOWN = PRICES["claude-fable-5-1"]  # unknown model: assume the most expensive tier, never undercount


def _rates(model: str, prompt_tokens: int) -> tuple[float, float, float]:
    m = model.lower()
    if m.startswith("claude-haiku-5-5"):
        return HAIKU_5_5[0] if prompt_tokens <= 100_000 else HAIKU_5_5[1]
    for prefix in sorted(PRICES, key=len, reverse=True):  # longest match: "claude-opus-5-5" before "claude-opus-5"
        if m.startswith(prefix):
            return PRICES[prefix]
    return UNKNOWN


def known(model: str) -> bool:
    m = model.lower()
    return m.startswith("claude-haiku-5-5") or any(m.startswith(p) for p in PRICES)


def claude_cost(model: str, usage: dict[str, Any]) -> float:
    """USD for one Messages API response's `usage`."""
    inp = int(usage.get("input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or 0)
    write = int(usage.get("cache_creation_input_tokens") or 0)
    split = usage.get("cache_creation") or {}
    w1h = int(split.get("ephemeral_1h_input_tokens") or 0)
    w5m = int(split.get("ephemeral_5m_input_tokens") or 0) if split else write
    if split and w1h + w5m < write:
        w5m = write - w1h
    i, o, r = _rates(model, inp + read + write)
    return (inp * i + out * o + read * r + w5m * i * 1.25 + w1h * i * 2.0) / 1e6
