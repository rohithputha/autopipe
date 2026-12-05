# 0003 — How the gpu_hours budget is metered

Status: accepted

Each job is charged `wall-seconds x max(1, requested GPUs)`, accumulated live while it runs. Charging even CPU-only
jobs keeps the budget a hard ceiling on what the run can consume on the compute pool. The scheduler projects usage
every poll (running jobs included). When any of `gpu_hours`, `api_usd` or `wall_clock_hours` would be exceeded, it
kills every running job, marks those experiments `killed_budget`, and the run ends in `budget_exceeded` with a report.

Separately, each experiment's *deployment* latency and cost (for the spec's constraints) are estimated from the
registry's declared `latency_s_per_call[target]` and `usd_per_call`. The sandbox's speed is not a stand-in for the
target hardware.

`wall_clock_hours` counts active work only. Time spent waiting at a human gate does not count.
