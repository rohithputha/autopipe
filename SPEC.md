# AutoPipe — Build Spec for Coding Agents

> Working name. Customers describe a multimodal task in plain English and upload sample data. Auto-research agents investigate approaches, build an eval set, try candidate pipelines (off-the-shelf models, fine-tunes, custom heads), and ship the one that measurably wins: a deployable pipeline plus a report that shows the evidence.

This file is the source of truth for coding agents working in this repo. Read it fully before starting any task. When something here conflicts with a ticket, this file wins unless the ticket says otherwise.

---

## 1. Product in one paragraph

A user writes something like *"From our warehouse CCTV, flag every moment a forklift comes within 2 meters of a person, with a timestamp and a clip."* They upload 20–200 sample videos (and optionally a few labeled examples). AutoPipe:

1. Turns the request into a **Task Spec** (inputs, outputs, success metric, latency and cost limits).
2. **Researches** approaches (papers, model hubs, known baselines) and proposes 3–6 candidate pipelines.
3. **Builds an eval set first**: auto-labels with strong models, then asks the user to confirm a small sample.
4. **Runs experiments**: zero-shot baselines, then compositions, then fine-tunes if needed.
5. **Picks the winner** by the agreed metric within budget, packages it (Docker + HTTP API + batch CLI), and writes a **Run Report**.

Core promise: **no pipeline ships without beating a baseline on an eval set the user signed off.**

---

## 2. Principles (non-negotiable)

1. **Eval before build.** No candidate gets trained or tuned until the eval set and metric are frozen.
2. **Baselines first.** Every run starts with the simplest working approach (e.g. a VLM prompted per frame). Everything else must beat it.
3. **Budgets are hard limits.** Every run has a GPU-hours, API-dollars and wall-clock budget. The orchestrator kills work that exceeds them.
4. **Everything is reproducible.** Every experiment logs its config, code hash, data version, seed and metrics. A shipped pipeline can be rebuilt from its manifest alone.
5. **Humans confirm at two gates**: (a) Task Spec + eval sample, and (b) final pipeline before export. Everything between is autonomous.
6. **Time-based data first.** Video, audio and sensor streams are first-class. Single images are a special case of video.

---

## 3. User flow

```
[Describe task] -> [Upload data] -> Task Spec draft -> GATE 1: user confirms spec + 20-50 eval labels
   -> Research -> Candidate plans -> Experiments (parallel, budgeted) -> Leaderboard
   -> GATE 2: user reviews winner + failure cases -> Export (Docker/API/CLI) + Run Report
```

The user can watch a live leaderboard and stop the run at any time.

---

## 4. System architecture

```
                         ┌──────────────────────┐
  Web UI / CLI  ───────▶ │      API server      │ (FastAPI)
                         └─────────┬────────────┘
                                   │
                         ┌─────────▼────────────┐
                         │     Orchestrator     │  state machine per Run
                         └─┬───┬───┬───┬───┬────┘
          ┌────────────────┘   │   │   │   └──────────────────┐
          ▼                    ▼   ▼   ▼                      ▼
   Spec Agent          Data Profiler  Research Agent    Eval Builder
                                   │
                         ┌─────────▼────────────┐
                         │   Experiment Agent   │  writes pipeline code, launches jobs
                         └─────────┬────────────┘
                                   ▼
                         ┌──────────────────────┐
                         │  Sandbox Job Runner  │  Docker containers, GPU queue
                         └─────────┬────────────┘
                                   ▼
              Artifact Store (S3/minio) + Experiment DB (Postgres) + Model Registry
                                   ▼
                         Packager -> Docker image + API + Run Report
```

### 4.1 Components

| Component | Responsibility | Output |
|---|---|---|
| **Spec Agent** | Turns the free-text request plus data sample into a structured Task Spec; asks at most 3 clarifying questions | `task_spec.yaml` |
| **Data Profiler** | Probes uploads: modality, duration, fps, resolution, audio presence, corruption, class balance hints | `data_profile.json` |
| **Research Agent** | Searches papers, model hubs and docs; produces candidate approaches with rationale and expected cost | `research_notes.md`, `candidates.yaml` |
| **Eval Builder** | Picks a stratified eval subset, auto-labels with strong models, generates the labeling UI tasks, freezes the eval set after user confirmation | `eval_set/` (versioned) |
| **Experiment Agent** | Writes pipeline code from the building-block library, configures runs, reads results, proposes the next experiment | experiment configs + code |
| **Sandbox Job Runner** | Runs each experiment in an isolated container with resource limits; streams logs and metrics | metrics, artifacts |
| **Orchestrator** | Run state machine, budget enforcement, parallelism, retries, gate handling | run state |
| **Packager** | Builds a deployable artifact for the winning pipeline | Docker image, `pipeline.yaml`, API, CLI |
| **Reporter** | Writes the Run Report: what was tried, the leaderboard, failure cases, cost | `run_report.md` |

---

## 5. Core data contracts

### 5.1 Task Spec (`task_spec.yaml`)

```yaml
task_id: tsk_01H...
title: Forklift–person proximity alerts
description: >
  Flag every moment a forklift comes within 2 m of a person in warehouse CCTV.
modality: video            # video | audio | image | multimodal
input:
  format: mp4
  typical_duration_s: 600
  fps: 15
output:
  type: temporal_events    # classification | detection | temporal_events | retrieval | caption | segmentation
  schema:
    start_s: float
    end_s: float
    label: str
    confidence: float
    evidence_clip_uri: str
metric:
  primary: event_f1@iou0.5
  secondary: [precision, recall, latency_p95_ms]
  min_acceptable: 0.75
constraints:
  max_latency_per_minute_video_s: 30
  deploy_target: gpu_t4    # cpu | gpu_t4 | gpu_a10 | edge_jetson
  max_cost_per_hour_video_usd: 0.50
budget:
  gpu_hours: 20
  api_usd: 50
  wall_clock_hours: 24
```

### 5.2 Candidate (`candidates.yaml` entry)

```yaml
- id: cand_vlm_zeroshot
  family: baseline
  description: Sample 1 fps, ask a VLM per frame, merge consecutive positives into events
  blocks: [frame_sampler, vlm_classifier, temporal_merger]
  expected_cost: low
  expected_quality: medium
- id: cand_det_track_geom
  family: composition
  description: Open-vocab detector -> tracker -> ground-plane distance estimate -> rule
  blocks: [frame_sampler, detector, tracker, depth_or_homography, rule_engine, temporal_merger]
- id: cand_finetune_detector
  family: finetune
  description: Fine-tune a small detector on auto-labeled frames, then same as above
  requires: [auto_labels>=2000]
```

### 5.3 Experiment record (Postgres)

```
experiments(id, run_id, candidate_id, parent_id, config_json, code_hash,
            data_version, eval_version, seed, status, metrics_json,
            gpu_seconds, api_usd, started_at, finished_at, artifact_uri, notes)
```

### 5.4 Pipeline manifest (`pipeline.yaml`)

A pipeline is a DAG of **blocks**. Every block has a typed input/output so agents can compose them safely.

```yaml
pipeline_id: pl_...
blocks:
  - id: sampler
    type: frame_sampler
    params: {fps: 2}
  - id: det
    type: detector
    params: {model: "registry://det-small-ft@v3", classes: [person, forklift], conf: 0.35}
    inputs: [sampler.frames]
  - id: trk
    type: tracker
    params: {algo: bytetrack}
    inputs: [det.boxes]
  - id: rule
    type: rule_engine
    params: {expr: "distance(person, forklift) < 2.0"}
    inputs: [trk.tracks, geo.homography]
  - id: merge
    type: temporal_merger
    params: {gap_s: 1.0, min_len_s: 0.5}
    inputs: [rule.hits]
outputs: [merge.events]
```

---

## 6. Building-block library (v1)

Agents compose pipelines from these blocks. Adding a new block requires a typed interface, a unit test, and a short entry in `blocks/README.md`.

**Ingest / sampling**: `video_decoder`, `frame_sampler` (fixed fps, scene-change, motion-gated), `audio_extractor`, `shot_segmenter`, `clip_windower`

**Perception**: `detector` (open-vocab and closed-set), `segmenter`, `tracker`, `pose_estimator`, `depth_estimator`, `ocr`, `asr`, `audio_event_classifier`

**Embeddings & retrieval**: `image_embedder`, `video_clip_embedder`, `text_embedder`, `vector_index`, `temporal_graph_builder` (entities, events and their relations over time)

**Reasoning**: `vlm_classifier`, `vlm_captioner`, `llm_judge`, `rule_engine`

**Temporal post-processing**: `temporal_merger`, `smoother`, `event_localizer`

**Training**: `auto_labeler`, `finetune_detector`, `finetune_classifier_head`, `lora_finetune_vlm`, `distill_to_small`

Model choices live in a **model registry** config, not in code, so agents can swap models without editing blocks.

---

## 7. The research → experiment loop

```
1. Baseline: run the cheapest candidate end to end on the eval set.
2. For each remaining candidate (cheapest first, parallel up to N):
     run -> score -> log
3. Look at the leaderboard + failure cases:
     - Errors are mostly perception?   -> try a stronger or fine-tuned perception block
     - Errors are mostly temporal?     -> tune sampling/merging, add tracking
     - Errors are mostly semantic?     -> VLM verification stage on candidate events
     - Too slow / too costly?          -> distill, lower fps, gate with a cheap first stage
4. Propose at most K new experiments per round, each with a one-line hypothesis.
5. Stop when: metric >= min_acceptable AND 2 rounds without >1% gain, OR budget reached.
```

**Rules for the Experiment Agent:**
- Every experiment states a hypothesis in `notes` before it runs.
- Change one major thing per experiment unless the hypothesis requires more.
- Never touch the eval set. Training data and eval data must not overlap (enforced by hash check).
- Look at failure cases (at least 10 per round) before proposing the next experiments, not just the aggregate metric.

---

## 8. Eval Builder details

1. **Stratified sampling**: pick eval clips across sources, lighting, time of day and length using the data profile.
2. **Auto-label** with the strongest available models (expensive is fine here, since this is a small set).
3. **Human confirmation**: show 20–50 items in a fast labeling UI (accept / fix / reject). Track agreement rate.
4. If agreement < 80%, the spec is probably ambiguous: send back to the Spec Agent with the disagreements.
5. **Freeze** as `eval_vN`, content-hashed. Any change creates a new version and invalidates leaderboard comparisons across versions.
6. Metrics are implemented in `evals/metrics/` with unit tests on hand-made fixtures.

---

## 9. Tech stack (default; change only with a reason in the PR)

- **Language**: Python 3.12 for backend/ML; TypeScript + Next.js for the web UI
- **API**: FastAPI, Pydantic v2 for all contracts
- **Orchestration**: a simple Postgres-backed state machine to start; Temporal later if needed
- **Jobs**: Docker containers; local GPU or a cloud GPU provider via a `JobBackend` interface
- **Storage**: S3-compatible (minio locally), Postgres
- **ML**: PyTorch, ffmpeg/PyAV, a HF-compatible model hub client, ONNX/TensorRT export for packaging
- **Agents**: Claude via API, with tool calls; each agent is a module with a prompt file, a tool list and typed outputs
- **Tracking**: own experiments table (Section 5.3); optional MLflow export
- **Testing**: pytest, plus small golden fixture videos under `fixtures/` (each under 5 MB)

---

## 10. Repo layout

```
autopipe/
  CLAUDE.md                 # short pointer to this spec + coding rules
  SPEC.md                   # this file
  api/                      # FastAPI app, routes, auth
  orchestrator/             # run state machine, budgets, gates
  agents/
    spec_agent/  research_agent/  eval_builder/  experiment_agent/  reporter/
      prompt.md  tools.py  agent.py  schemas.py  tests/
  blocks/                   # building-block library (Section 6)
  pipelines/                # DAG runtime, manifest loader, validation
  registry/                 # model registry config + loaders
  runner/                   # JobBackend interface, docker + gpu backends
  evals/                    # metrics, eval set versioning, labeling task export
  packager/                 # docker build, API template, CLI template
  web/                      # Next.js UI: task form, labeling, leaderboard, report
  fixtures/                 # tiny test videos/audio + expected outputs
  examples/                 # end-to-end example tasks (Section 13)
  scripts/
```

---

## 11. Milestones and acceptance criteria

Build in order. A milestone is done only when its acceptance checks pass in CI.

### M0 — Skeleton (day 1–2)
- Repo layout, CI, lint, typecheck, pytest running.
- Pydantic models for Task Spec, Candidate, Experiment, Pipeline manifest.
- ✅ `pytest` green; `autopipe validate examples/*/task_spec.yaml` passes.

### M1 — Pipeline runtime + 6 blocks
- DAG runtime that loads `pipeline.yaml`, type-checks connections and runs locally.
- Blocks: `video_decoder`, `frame_sampler`, `detector`, `tracker`, `vlm_classifier`, `temporal_merger`.
- ✅ `autopipe run pipeline.yaml --input fixtures/forklift_10s.mp4` writes events JSON matching the fixture within tolerance.

### M2 — Evals
- Metrics: classification F1, detection mAP, temporal event F1@IoU, retrieval recall@k.
- Eval set versioning with content hashes; train/eval overlap check.
- ✅ Metric unit tests on hand-made fixtures; overlap check fails loudly on a planted duplicate.

### M3 — Experiment runner + budgets
- `JobBackend` with local Docker backend; GPU optional.
- Experiments table, budget enforcement, kill on exceed.
- ✅ A run with `gpu_hours: 0.01` is stopped and marked `budget_exceeded`.

### M4 — Agents v1 (Spec, Research, Experiment)
- Spec Agent produces a valid Task Spec from free text + data profile.
- Research Agent outputs at least 3 candidates using only registered blocks.
- Experiment Agent runs the baseline-first loop (Section 7) for 2 rounds.
- ✅ On `examples/forklift_proximity`, a full run completes unattended and the leaderboard has ≥3 entries, including a baseline.

### M5 — Eval Builder + labeling UI + gates
- Auto-labeling, the confirm/fix UI, the agreement check, and Gate 1 and Gate 2 in the orchestrator.
- ✅ A run pauses at Gate 1 and resumes after labels are submitted through the API.

### M6 — Fine-tuning path
- `auto_labeler` → `finetune_detector` → registry entry → reusable in pipelines.
- ✅ On one example, the fine-tuned candidate beats the zero-shot detector on the frozen eval set, or the report explains why not.

### M7 — Packaging + Run Report
- Docker image with an HTTP API (`POST /process`), a batch CLI and a `pipeline.yaml`.
- Run Report: spec, data profile, candidates tried, leaderboard, 10 failure cases with clips, cost breakdown, how to reproduce.
- ✅ `docker run` the exported image on a fixture and get the same outputs as in the run.

### M8 — Web UI
- Task form + upload, live leaderboard, labeling screen, report view, export button.
- ✅ Playwright end-to-end test: create task → confirm labels → see leaderboard → export.

---

## 12. Coding rules for agents

- Read `SPEC.md` and the relevant module README before changing code.
- Every public function has type hints; every contract is a Pydantic model.
- No model names hard-coded in blocks; use the registry.
- New block or metric ⇒ unit test + fixture.
- Keep fixtures tiny; never commit real customer data.
- Long-running work goes through `JobBackend`, never directly in API handlers.
- Log every experiment, including failed ones, with the reason it failed.
- If a design question isn't answered here, write the decision in `docs/decisions/NNNN-title.md` (a few lines) and proceed.
- Prefer boring, readable code over clever abstractions.

---

## 13. Example tasks (use as end-to-end tests)

1. **forklift_proximity** — Warehouse CCTV. Output: temporal events when a forklift is within 2 m of a person. Metric: event F1@IoU0.5.
2. **shelf_gap_detection** — Store shelf images or video. Output: bounding boxes of empty facings. Metric: mAP@0.5.
3. **robot_grasp_outcome** — Robot arm episode videos. Output: per-episode success/failure plus the failure time. Metric: accuracy + mean time error.
4. **meeting_action_items** — Meeting video with audio. Output: action items with speaker and timestamp. Metric: LLM-judge F1 against reference items.
5. **natural_language_clip_search** — Any long video set. Output: top-k clips for a text query. Metric: recall@5 on a held-out query set.

Each example folder contains `task_spec.yaml`, a tiny fixture set, reference labels and an expected minimum score for CI.

---

## 14. Out of scope for v1

- Real-time streaming (batch and near-real-time only)
- Training foundation models from scratch
- On-prem installs (cloud plus exported Docker only)
- Multi-tenant billing (single-tenant pilots first)
- Automatic labeling with no human confirmation

---

## 15. Open questions (decide during build, record in `docs/decisions/`)

- Which GPU provider to use behind `JobBackend` first
- How much of the Research Agent's paper search to cache across runs
- Pricing: per run, per processed hour of video, or per pilot
- Whether to expose the block library as an open-source SDK
