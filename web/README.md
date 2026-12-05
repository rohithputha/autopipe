# AutoPipe web UI

Next.js (App Router, TypeScript) front end for the AutoPipe platform API. Screens:

- `/` — new task: description, sample files, optional task spec (YAML/JSON), gate mode; recent runs.
- `/runs/{id}` — state badge + progress, live event timeline, spec summary with agent questions/assumptions,
  budget bars, live leaderboard, Stop; Gate 1 labeling screen (state `awaiting_gate1`) and Gate 2 approval
  (state `awaiting_gate2`) appear inline.
- `/runs/{id}/report` — rendered `run_report.md` and the Export (.zip) download.

## Development

```bash
# 1. API with the in-process worker (from the repo root)
AUTOPIPE_HOME=$(mktemp -d) AUTOPIPE_OFFLINE=1 autopipe api --worker --port 8000

# 2. UI
cd web
npm install
npm run dev            # http://localhost:3000
```

The API base URL comes from `NEXT_PUBLIC_API_URL` (default `http://localhost:8000`); it is baked in at build
time for `next build`.

Checks: `npm run typecheck` (tsc) and `npm run build`.

## End-to-end test (M8)

```bash
cd web
npm run e2e            # = playwright test --trace off
```

`playwright.config.ts` starts both servers itself: the API (`autopipe api --worker`, fresh temp `AUTOPIPE_HOME`,
`AUTOPIPE_OFFLINE=1`) on port 8000 and the app (`next build && next start`) on port 3000, so those ports must be
free (override with `E2E_API_PORT` / `E2E_WEB_PORT`). The test uploads `examples/shelf_gap_detection`, accepts all
Gate 1 labels, waits for the leaderboard and Gate 2, approves, opens the report and downloads the export.
If Playwright's bundled Chromium is missing it falls back to `/opt/pw-browsers/chromium` (or `PW_CHROMIUM_PATH`).
