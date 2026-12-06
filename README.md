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

## Download (v0.1.0)

A standalone executable for **Linux x86_64** is on the
[v0.1.0 release](https://github.com/rohithputha/autopipe/releases/tag/v0.1.0). It needs no Python install.

```bash
curl -LO https://github.com/rohithputha/autopipe/releases/download/v0.1.0/autopipe-0.1.0-linux-x86_64
chmod +x autopipe-0.1.0-linux-x86_64 && sudo mv autopipe-0.1.0-linux-x86_64 /usr/local/bin/autopipe
autopipe --version
```

- It contains the CLI and the REST API (`autopipe api --worker`). The web UI is not inside it: run it from a source
  checkout (`cd web && npm install && npm run dev`) against the executable's API.
- Built on Ubuntu 24.04: needs glibc 2.39 or newer (Ubuntu 24.04+, Debian 13+, Fedora 40+). No macOS or Windows
  build yet: on those, install from source (Quick start below), or build one with `scripts/build_executable.sh`.
- `ffmpeg` must be on PATH for video tasks. Agentic research also needs `python3` on PATH (or `AUTOPIPE_PYTHON`):
  agents' code runs in its own virtualenv, never inside the executable.
- The example tasks are in the source archive on the release page (`examples/`).
- The executable cannot build the docker runner image (`--backend docker`); use a source install for that.
  Exports it makes install AutoPipe from this release's source archive when their image is built.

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

**Sign in with Claude:** `autopipe login` opens a browser to sign in to your Claude Console account. There is no API
key to create or paste (decision 0016), and `autopipe whoami` shows what AutoPipe uses. Usage is billed to that
Console organization. If you have a Max, Ultra or Team plan, link its monthly API credits to that organization on
claude.ai (Settings → Billing). A claude.ai login itself can't be used by third-party apps, and Pro plans include
no API credits. Servers and CI can set `ANTHROPIC_API_KEY` instead.

With Claude credentials and without `AUTOPIPE_OFFLINE`, agents run as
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
| `autopipe/research/` | agentic research (decision 0015): agent platform (Managed Agents / scripted), Researcher + Engineer supervisors, candidate contract, scoring with a hidden test split |
| `autopipe/orchestrator/` | run state machine (`engine.py`) and budgeted scheduler (`scheduler.py`) |
| `autopipe/runner/` | `JobBackend`: local processes or Docker containers (no network, resource limits) |
| `autopipe/packager/` | export: pinned pipeline, models, provenance, expected outputs, Dockerfile, HTTP server |
| `autopipe/api/` | platform REST API (FastAPI) |
| `web/` | Next.js UI and Playwright e2e test |
| `examples/` | the five example tasks (§13): spec, data, reference labels, reference pipeline, expected score |
| `fixtures/` | tiny golden inputs and expected outputs |

## Agentic research (`research_mode: agentic`)

Instead of picking from the catalog, a Researcher agent searches the web and proposes 3-6 approaches. Then one
long-running Engineer agent per approach writes real code (a `predict.py` directory, see
`autopipe/research/contract.py`), submits it, reads its dev-split scores and failure cases, and iterates. The platform
scores every submission in a sandboxed job, logs it as an experiment, and picks the winner on a hidden test split
the agents never see. The winning code is exported with a small HTTP server and a Dockerfile.

```bash
autopipe new --description "..." --data ./data --research agentic --agent-budget-usd 15 --drive
```

Humans steer from the web UI (run page: "Waiting for you" inbox and agents board; one thread page per agent) or the API. The UI follows the "decisions + threads" part of `docs/design/interaction/`:

| | |
|---|---|
| `GET /runs/{id}/agents` | each agent's status, spend vs. budget, submissions, best dev score, Console trace link |
| `POST /runs/{id}/agents/{agent}/message` | a message delivered to the live session ("try a smaller pose model") |
| `POST /runs/{id}/agents/{agent}/interrupt` | stop what it is doing now |
| `POST /runs/{id}/agents/{agent}/budget` | raise a paused agent's hard spend limit (within the run budget) |
| `GET /runs/{id}/questions`, `POST .../questions/{q}/answer` | the inbox of `ask_human` questions |

Sessions run on Claude Managed Agents. They need Claude credentials (`autopipe login`, or `ANTHROPIC_API_KEY`)
and `AUTOPIPE_OFFLINE` unset. Set
`AUTOPIPE_MA_SANDBOX=self_hosted` with `AUTOPIPE_MA_ENVIRONMENT_ID` and `ANTHROPIC_ENVIRONMENT_KEY` to run agents'
tools on your own GPU host. Caveats:
- **The live Managed Agents path is untested.** Tests drive the whole loop with scripted agents (`ScriptedPlatform`)
  and check the API calls against the SDK through a mocked HTTP transport. No run against the real service yet.
- Scoring runs agent-written `setup.sh` / `pip install` with network access. With the `local` backend that is your
  machine: use `--backend docker` for anything real.

### Agents on your ChatGPT plan (`--agents chatgpt`)

"Continue with ChatGPT" (top bar of the web UI, or `autopipe login --chatgpt`) signs in with OpenAI's
subscription-sharing flow, so agents use your ChatGPT plan (Go, Plus, Pro or Business) instead of API billing.
OpenAI runs no agent loop for this, so AutoPipe runs one locally (`autopipe/research/chatgpt_platform.py`): it calls
the Responses API with your sign-in and runs the model's `bash` and file tools in a docker container per session
(or, only if you set `AUTOPIPE_CHATGPT_SANDBOX=local`, directly on your machine).

```bash
autopipe login --chatgpt          # browser sign-in; callback on http://127.0.0.1:1455
autopipe new --description "..." --data ./data --research agentic --agents chatgpt --drive
```

- **Allowed use:** OpenAI permits this for personal projects run locally and open-source projects. Hosted or paid
  deployments must join OpenAI's waitlist first.
- **Limits:** usage counts against your plan and any per-app limit you set in ChatGPT (Settings → Usage → App
  limits). Sessions report $0 and are capped in model calls instead (`AUTOPIPE_CHATGPT_MAX_CALLS`, default 150);
  at the cap, or at the plan's limit, an agent pauses and asks you to let it continue.
- Sign-in must happen on the machine that runs AutoPipe. For a remote box, sign in locally and copy
  `$AUTOPIPE_HOME/chatgpt/` over SSH.
- `AUTOPIPE_CHATGPT_MODEL` picks the model; by default the first one your plan lists for apps.
- **Untested against OpenAI's live service.** Tests use fake OAuth and Responses endpoints. See decision 0017.

### Running agents on Hermes Agent (`--harness hermes`)

[Hermes Agent](https://github.com/NousResearch/hermes-agent) can run the agents locally, for Claude or ChatGPT.
Each agent gets its own Hermes profile and gateway. Model calls go through AutoPipe's local model proxy, which
holds the credentials (your Claude sign-in or key, or your ChatGPT sign-in), meters spend, and enforces each
agent's budget. Hermes itself is given no real key. AutoPipe's tools reach Hermes over MCP.

```bash
# install Hermes Agent per its README; `hermes` on PATH, or set AUTOPIPE_HERMES_BIN
autopipe hermes-setup          # one-time: prepares $AUTOPIPE_HOME/hermes (leaves ~/.hermes alone)
autopipe new --description "..." --data ./data --research agentic --agents chatgpt --harness hermes --drive
```

- Harnesses: `managed` (Claude Managed Agents, Claude only), `loop` (the built-in loop, ChatGPT only), `hermes`
  (both). `default` means Managed Agents for Claude, and for ChatGPT Hermes if it is set up, else the loop.
- Agents' commands run in Hermes's docker backend; `AUTOPIPE_HERMES_SANDBOX=local` runs them directly on your
  machine (not isolated).
- Claude spend is estimated at list price from each response's usage; check the Console for the bill.
- Tested against a real Hermes install with scripted fake models only. The docker backend and real models through
  the proxy are untested. Set `AUTOPIPE_TEST_HERMES_BIN` and `AUTOPIPE_TEST_HERMES_HOME` to run
  `pytest -m hermes`. See decision 0018.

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
- In `catalog` mode the Research Agent does not search papers live (decision 0006); `agentic` mode does.
- Compute budgets meter job wall time × GPUs (decision 0003). Postgres is supported but SQLite is the default
  (decision 0004).
