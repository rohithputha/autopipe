# 0001 — Python package layout

Status: accepted

SPEC §10 lists `api/`, `orchestrator/`, `agents/` … at the repo root. We keep that structure but nest the Python
modules under one importable package, `autopipe/` (so `autopipe/api`, `autopipe/orchestrator`, …), with `web/`,
`fixtures/`, `examples/`, `scripts/`, `docs/` and `tests/` at the repo root. One package gives one wheel, which is what
the job-runner image and every exported pipeline image install. Agent tests live in `tests/` instead of a `tests/`
folder per agent, so a single `pytest` run picks everything up.
