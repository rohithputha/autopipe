# AutoPipe

Describe a multimodal task in plain English, upload sample data, and get back a tested, deployable pipeline
plus a report that shows the evidence. `SPEC.md` is the full build spec; `docs/decisions/` records the design choices
made while building it.

```
description + data ─▶ Data Profiler ─▶ Spec Agent ─▶ Eval Builder ─▶ [GATE 1: human confirms labels]
   ─▶ eval set frozen (eval_vN, content-hashed) ─▶ Research Agent (3-6 candidates incl. a baseline)
   ─▶ Experiment Agent ⇄ Scheduler/JobBackend (budgeted rounds: baseline, candidates, one-change tweaks)
   ─▶ [GATE 2: human approves the winner] ─▶ Packager (Docker + POST /process + batch CLI) ─▶ Run Report
```

## Quick start

```bash
pip install -e ".[dev]"            # Python ≥3.12, ffmpeg on PATH
export AUTOPIPE_OFFLINE=1          # optional: offline agent policies, no LLM calls

autopipe validate examples/*/task_spec.yaml
autopipe run examples/forklift_proximity/pipeline.yaml --input fixtures/forklift_10s.mp4

# a full unattended run on an example (Gate 1 answered from reference labels, disclosed in the report)
autopipe new --description "Alert when a forklift is within 2 m of a person" \
    --data examples/forklift_proximity/data --task-spec examples/forklift_proximity/task_spec.yaml \
    --labels examples/forklift_proximity/labels --gate-mode auto --drive
autopipe status <run_id>           # state, leaderboard, recent events
cat ~/.autopipe/runs/<run_id>/run_report.md

# the platform with a human in the loop
autopipe api --worker              # REST API on :8000 with an in-process worker
cd web && npm install && npm run dev   # UI on :3000 (task form, labeling, leaderboard, report, export)
```

With Claude credentials (`ant auth login`, or `ANTHROPIC_API_KEY`) and without `AUTOPIPE_OFFLINE`, agents run as
Claude tool-use loops (`claude-opus-5-5`). Claude-backed blocks (VLM classifier, captioner, extractor, LLM judge) also
become available.

## Layout

| path | what |
|---|---|
| `autopipe/contracts/` | Pydantic contracts: `TaskSpec` (§5.1), `Candidate` (§5.2), `ExperimentRecord` (§5.3), `PipelineManifest` (§5.4) |
| `autopipe/blocks/` | building-block library (§6), see `autopipe/blocks/README.md` |
| `autopipe/pipelines/` | typed DAG runtime: validation, topological execution, cost metering |
| `autopipe/registry/` | model registry (`registry://name@version`); fine-tunes are registered with their lineage |
| `autopipe/evals/` | metrics (event F1, mAP, accuracy and time error, recall@k, judge F1), eval-set versioning, harness |
| `autopipe/agents/` | `spec_agent`, `research_agent`, `eval_builder`, `experiment_agent`, `reporter` (prompt/tools/agent/schemas) |
| `autopipe/orchestrator/` | run state machine (`engine.py`) and budgeted scheduler (`scheduler.py`) |
| `autopipe/runner/` | `JobBackend`: local processes or Docker containers (no network, resource limits) |
| `autopipe/packager/` | export: pinned pipeline, models, provenance, expected outputs, Dockerfile, HTTP server |
| `autopipe/api/` | platform REST API (FastAPI) |
| `web/` | Next.js UI and Playwright e2e test |
| `examples/` | the five example tasks (§13): spec, data, reference labels, reference pipeline, expected score |
| `fixtures/` | tiny golden inputs and expected outputs |

## Milestones (SPEC §11) and their checks

| | acceptance check | test |
|---|---|---|
| M0 | `autopipe validate examples/*/task_spec.yaml` | `tests/test_contracts.py` |
| M1 | `autopipe run pipeline.yaml --input fixtures/forklift_10s.mp4` matches the expected fixture | `tests/test_runtime_blocks.py` |
| M2 | metrics match hand-computed fixtures; a planted duplicate fails the overlap check loudly | `tests/test_metrics.py`, `tests/test_eval_versioning.py` |
| M3 | a run with `gpu_hours: 0.01` stops as `budget_exceeded` | `tests/test_budget.py` |
| M4 | forklift runs unattended; leaderboard ≥3 entries including a baseline | `tests/test_e2e_runs.py` |
| M5 | run pauses at Gate 1 and resumes after labels are submitted via the API | `tests/test_api_gates.py` |
| M6 | the fine-tuned detector beats the zero-shot one (or the report explains why) | `tests/test_e2e_runs.py` |
| M7 | `docker run` of the exported image on a fixture reproduces the export-time outputs (CLI and HTTP) | `tests/test_export_docker.py` |
| M8 | Playwright: create task → confirm labels → leaderboard → export | `web/e2e/run.spec.ts` |

Every example's reference pipeline also meets its expected minimum score (`tests/test_examples.py`). The full
check list is in `.github/workflows/ci.yml` and `CLAUDE.md`.

## What to know before relying on it

- **Models and data are simulated.** Offline, the registry's detectors, VLM, captioner, ASR and extractor are
  classical-CV / pattern stand-ins marked `simulated: true`, and the example data is generated synthetically with exact
  ground truth (decision 0002). This makes the whole loop reproducible in CI, but the scores show the machinery working,
  not real-world model quality. Real backends (Claude, YOLO, faster-whisper) are registered and used when available.
- The Research Agent does not search papers live in v1 (decision 0006).
- Compute budgets meter job wall time × GPUs (decision 0003). Postgres is supported but SQLite is the default
  (decision 0004).
