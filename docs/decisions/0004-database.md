# 0004 — SQLite by default, Postgres in deployment

Status: accepted

The state machine uses SQLAlchemy Core with one schema (`runs`, `experiments`, `run_events`). The default is SQLite
in WAL mode under `$AUTOPIPE_HOME`, so the CLI and tests need no services. Set `AUTOPIPE_DB_URL=postgresql+psycopg://…`
to run on Postgres, as SPEC §9 asks for in deployment. No SQLite-specific SQL is used.
