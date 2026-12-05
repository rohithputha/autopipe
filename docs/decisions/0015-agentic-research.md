# 0015 Agentic research: agents write the candidates, the platform scores them

**Context.** In v1, research picks from a fixed catalog and experiments tweak block pipelines. Real tasks need
code: new models, training, glue. The user asked for long-running coding agents.

**Decision.** `research_mode: agentic` (opt-in; `catalog` stays the default and the only mode offline):
- A **Researcher** session (web search/fetch) proposes 3-6 candidates via `submit_research`, validated by Pydantic
  (exactly one baseline).
- One **Engineer** session per candidate writes a directory with `predict.py` (contract in `research/contract.py`)
  and calls `submit_candidate`. The platform scores it through `JobBackend` in two jobs: setup *with* network
  (pip, weights), then prediction *without* network. Every submission becomes an experiment row (failed ones
  too), with the agent's hypothesis, code hash and the scored snapshot.
- The frozen eval set is split deterministically into **dev (40%, labels shown to agents)** and a **hidden test**
  split. Agents get dev metrics and dev failure cases only. The winner and Gate 2 use test metrics. Selecting
  the max over many submissions on test is still mildly optimistic; this is reported, not corrected. If the set is
  too small to split, both splits are the whole set and the report says so.
- Sessions run on **Claude Managed Agents** (`ManagedAgentsPlatform`): Anthropic hosts the agent loop and keeps
  it resumable; each session has a hard dollar budget. Tools run in a cloud container (limited network: package
  registries + a research host list) or, for GPUs, in a self-hosted environment whose worker runs in our process.
- Engineer budgets default to 90% of the remaining API budget split evenly; agents get 90% of the remaining wall
  clock, keeping the rest for Gate 2 and packaging. Hitting a session budget pauses that agent; in human mode it
  waits for a raise (`POST .../budget`), in auto mode it stops.
- Human steering goes through the DB (`agent_messages`): messages, interrupts, budget raises, and answers to
  `ask_human` questions. A control thread delivers them, so the API can run in another process. Auto mode answers
  questions with "use your best judgment". Permission prompts the server's auto policy can't decide go to the human
  (refused in auto mode).
- The winner exports as its snapshot + a stdlib `serve.py` + Dockerfile (`packager/code_export.py`).

**Risks.** Setup runs agent-written code with network on the scoring host: use the docker backend for that in
production. The Managed Agents path is checked against the SDK with a mocked transport; it has not run against
the live service from this repository yet.
