# 0014 — Web UI stack

Status: accepted

`web/` is a Next.js (App Router, TypeScript) app made only of client components that call the platform API with
`fetch` (base URL from `NEXT_PUBLIC_API_URL`, default `http://localhost:8000`); there is no Next.js server-side data
layer, so the API stays the single source of truth. No UI kit: one `globals.css`. Live progress is plain polling
(`/events?after=N` and the run every 1.5 s, leaderboard every 3 s) instead of websockets. The run report is rendered
with `marked`, with raw HTML escaped and link/image URLs limited to http(s)/relative, so a report can never run script.
The M8 Playwright test (`web/e2e/run.spec.ts`) starts both the API (`--worker`, fresh `AUTOPIPE_HOME`, offline) and
the built app itself.
