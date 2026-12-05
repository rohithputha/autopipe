# 0012 — Pricing and open-sourcing the block library (open questions 3 and 4)

Status: deferred (product decisions)

- Pricing: the platform already meters what each candidate model would cost. Every experiment records
  `api_usd_per_hour_video`, deploy latency per video-minute and compute seconds, and each run records total spend.
  That covers per-run, per-processed-hour and per-pilot pricing, so no engineering choice is forced yet.
- SDK: `autopipe.blocks`, `autopipe.pipelines` and `autopipe.registry` do not import the platform (`api`,
  `orchestrator`, `storage`). The exported image already uses them standalone, so publishing them as an SDK later is
  mostly a packaging task.
