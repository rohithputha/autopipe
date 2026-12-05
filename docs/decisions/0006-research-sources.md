# 0006 — Research Agent sources and caching (open question 2)

Status: accepted for v1

v1 does no live paper or hub search. The Research Agent works from the block catalogue, the model registry (with
declared cost and latency) and the model's own knowledge. It writes `research_notes.md` and 3–6 candidates, always
including a baseline. This keeps runs reproducible and offline-capable. Notes are per run and not cached.
When a search tool is added, cache results by (query, date bucket) in the artifact store, shared across runs of the
same organisation, and record the cache key in the notes.
