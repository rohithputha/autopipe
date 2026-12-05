"""Experiment DB (SPEC 5.3). SQLAlchemy Core; Postgres in production (AUTOPIPE_DB_URL), SQLite by default."""

from __future__ import annotations

import json
import os
import threading
import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    event,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Engine

from autopipe.contracts.experiment import ExperimentRecord, ExperimentStatus, RunState
from autopipe.registry import autopipe_home

metadata = MetaData()

runs = Table(
    "runs", metadata,
    Column("id", String(40), primary_key=True),
    Column("task_id", String(80)),
    Column("state", String(32), nullable=False),
    Column("description", Text),
    Column("data_dir", Text),
    Column("gate_mode", String(16)),
    Column("options_json", JSON, default=dict),
    Column("spec_json", JSON),
    Column("profile_json", JSON),
    Column("usage_json", JSON, default=dict),
    Column("eval_version", String(40)),
    Column("winner_experiment_id", String(40)),
    Column("round", Integer, default=0),
    Column("stop_requested", Integer, default=0),
    Column("error", Text),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)

experiments = Table(
    "experiments", metadata,
    Column("id", String(40), primary_key=True),
    Column("run_id", String(40), index=True),
    Column("candidate_id", String(80)),
    Column("parent_id", String(40)),
    Column("config_json", JSON),
    Column("code_hash", String(64)),
    Column("data_version", String(80)),
    Column("eval_version", String(80)),
    Column("seed", Integer),
    Column("status", String(24)),
    Column("metrics_json", JSON),
    Column("gpu_seconds", Float, default=0.0),
    Column("api_usd", Float, default=0.0),
    Column("started_at", DateTime(timezone=True)),
    Column("finished_at", DateTime(timezone=True)),
    Column("artifact_uri", Text),
    Column("notes", Text),
)

run_events = Table(
    "run_events", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(40), index=True),
    Column("ts", DateTime(timezone=True)),
    Column("kind", String(40)),
    Column("message", Text),
    Column("data_json", JSON),
)

# One row per agent session (researcher or engineer) of a run.
agent_sessions = Table(
    "agent_sessions", metadata,
    Column("id", String(40), primary_key=True),
    Column("run_id", String(40), index=True),
    Column("candidate_id", String(80)),
    Column("kind", String(16)),  # researcher | engineer
    Column("platform", String(24)),
    Column("session_id", String(120)),
    Column("status", String(24)),  # starting | running | waiting_human | budget_paused | finished | failed | stopped
    Column("budget_usd", Float, default=0.0),
    Column("cost_usd", Float, default=0.0),
    Column("submissions", Integer, default=0),
    Column("best_dev", Float),
    Column("trace_url", Text),
    Column("workspace", Text),
    Column("last_message", Text),
    Column("data_json", JSON),
    Column("created_at", DateTime(timezone=True)),
    Column("updated_at", DateTime(timezone=True)),
)

# Human <-> agent channel. direction "to_agent": message | interrupt | budget (queued until delivered);
# direction "from_agent": question (open until answered) | note.
agent_messages = Table(
    "agent_messages", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("run_id", String(40), index=True),
    Column("agent_id", String(40), index=True),
    Column("direction", String(12)),
    Column("kind", String(16)),
    Column("text", Text),
    Column("answer", Text),
    Column("status", String(16)),  # pending | delivered | open | answered | expired
    Column("data_json", JSON),
    Column("ts", DateTime(timezone=True)),
    Column("answered_at", DateTime(timezone=True)),
)


def now() -> datetime:
    return datetime.now(UTC)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


class DB:
    _engines: dict[str, Engine] = {}
    _lock = threading.Lock()

    def __init__(self, url: str | None = None):
        url = url or os.environ.get("AUTOPIPE_DB_URL") or f"sqlite:///{autopipe_home() / 'autopipe.db'}"
        with self._lock:
            if url not in self._engines:
                eng = create_engine(url, future=True)
                if url.startswith("sqlite"):
                    @event.listens_for(eng, "connect")
                    def _wal(dbapi_conn: Any, _: Any) -> None:
                        cur = dbapi_conn.cursor()
                        cur.execute("PRAGMA journal_mode=WAL")
                        cur.execute("PRAGMA busy_timeout=10000")
                        cur.close()
                metadata.create_all(eng)
                self._engines[url] = eng
        self.engine = self._engines[url]
        self.url = url

    # ------------------------------------------------------------------ runs
    def create_run(self, **fields: Any) -> str:
        rid = new_id("run")
        with self.engine.begin() as c:
            c.execute(insert(runs).values(id=rid, state=RunState.created.value, created_at=now(), updated_at=now(),
                                          usage_json={}, round=0, stop_requested=0, **fields))
        self.log(rid, "state", "run created")
        return rid

    def get_run(self, run_id: str) -> dict[str, Any]:
        with self.engine.connect() as c:
            row = c.execute(select(runs).where(runs.c.id == run_id)).mappings().first()
        if row is None:
            raise KeyError(f"run {run_id} not found")
        return dict(row)

    def list_runs(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(runs).order_by(runs.c.created_at.desc()).limit(limit)).mappings().all()
        return [dict(r) for r in rows]

    def update_run(self, run_id: str, **fields: Any) -> None:
        with self.engine.begin() as c:
            c.execute(update(runs).where(runs.c.id == run_id).values(updated_at=now(), **fields))

    def set_state(self, run_id: str, state: RunState, message: str = "", data: dict[str, Any] | None = None,
                  **fields: Any) -> None:
        self.update_run(run_id, state=state.value, **fields)
        self.log(run_id, "state", message or f"-> {state.value}", {"state": state.value, **(data or {})})

    # ------------------------------------------------------------------ experiments
    def insert_experiment(self, rec: ExperimentRecord) -> None:
        with self.engine.begin() as c:
            c.execute(insert(experiments).values(**rec.model_dump(mode="python")))

    def update_experiment(self, exp_id: str, **fields: Any) -> None:
        if "status" in fields and isinstance(fields["status"], ExperimentStatus):
            fields["status"] = fields["status"].value
        with self.engine.begin() as c:
            c.execute(update(experiments).where(experiments.c.id == exp_id).values(**fields))

    def get_experiment(self, exp_id: str) -> ExperimentRecord:
        with self.engine.connect() as c:
            row = c.execute(select(experiments).where(experiments.c.id == exp_id)).mappings().first()
        if row is None:
            raise KeyError(exp_id)
        return ExperimentRecord.model_validate(_tz(dict(row)))

    def list_experiments(self, run_id: str) -> list[ExperimentRecord]:
        with self.engine.connect() as c:
            rows = c.execute(select(experiments).where(experiments.c.run_id == run_id)
                             .order_by(experiments.c.started_at)).mappings().all()
        return [ExperimentRecord.model_validate(_tz(dict(r))) for r in rows]

    # ------------------------------------------------------------------ events
    def log(self, run_id: str, kind: str, message: str, data: dict[str, Any] | None = None) -> None:
        with self.engine.begin() as c:
            c.execute(insert(run_events).values(run_id=run_id, ts=now(), kind=kind, message=message,
                                                data_json=json.loads(json.dumps(data or {}, default=str))))

    def events(self, run_id: str, after_id: int = 0) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(run_events).where(run_events.c.run_id == run_id, run_events.c.id > after_id)
                             .order_by(run_events.c.id)).mappings().all()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------ agents
    def create_agent(self, run_id: str, candidate_id: str, kind: str, platform: str, budget_usd: float,
                     **fields: Any) -> str:
        aid = new_id("agt")
        with self.engine.begin() as c:
            c.execute(insert(agent_sessions).values(id=aid, run_id=run_id, candidate_id=candidate_id, kind=kind,
                                                    platform=platform, status="starting", budget_usd=budget_usd,
                                                    cost_usd=0.0, submissions=0, created_at=now(), updated_at=now(),
                                                    data_json={}, **fields))
        return aid

    def update_agent(self, agent_id: str, **fields: Any) -> None:
        with self.engine.begin() as c:
            c.execute(update(agent_sessions).where(agent_sessions.c.id == agent_id).values(updated_at=now(),
                                                                                          **fields))

    def get_agent(self, agent_id: str) -> dict[str, Any]:
        with self.engine.connect() as c:
            row = c.execute(select(agent_sessions).where(agent_sessions.c.id == agent_id)).mappings().first()
        if row is None:
            raise KeyError(f"agent {agent_id} not found")
        return dict(row)

    def list_agents(self, run_id: str) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(agent_sessions).where(agent_sessions.c.run_id == run_id)
                             .order_by(agent_sessions.c.created_at)).mappings().all()
        return [dict(r) for r in rows]

    def add_agent_message(self, run_id: str, agent_id: str, direction: str, kind: str, text: str,
                          data: dict[str, Any] | None = None) -> int:
        status = "pending" if direction == "to_agent" else ("open" if kind == "question" else "delivered")
        with self.engine.begin() as c:
            r = c.execute(insert(agent_messages).values(run_id=run_id, agent_id=agent_id, direction=direction,
                                                        kind=kind, text=text, status=status, ts=now(),
                                                        data_json=json.loads(json.dumps(data or {}, default=str))))
        pk = r.inserted_primary_key
        assert pk is not None
        return int(pk[0])

    def agent_messages(self, run_id: str, agent_id: str | None = None, direction: str | None = None,
                       status: str | None = None) -> list[dict[str, Any]]:
        q = select(agent_messages).where(agent_messages.c.run_id == run_id)
        if agent_id:
            q = q.where(agent_messages.c.agent_id == agent_id)
        if direction:
            q = q.where(agent_messages.c.direction == direction)
        if status:
            q = q.where(agent_messages.c.status == status)
        with self.engine.connect() as c:
            rows = c.execute(q.order_by(agent_messages.c.id)).mappings().all()
        return [dict(r) for r in rows]

    def get_agent_message(self, msg_id: int) -> dict[str, Any]:
        with self.engine.connect() as c:
            row = c.execute(select(agent_messages).where(agent_messages.c.id == msg_id)).mappings().first()
        if row is None:
            raise KeyError(f"message {msg_id} not found")
        return dict(row)

    def update_agent_message(self, msg_id: int, **fields: Any) -> None:
        with self.engine.begin() as c:
            c.execute(update(agent_messages).where(agent_messages.c.id == msg_id).values(**fields))


def _tz(row: dict[str, Any]) -> dict[str, Any]:
    for k in ("started_at", "finished_at"):
        v = row.get(k)
        if isinstance(v, datetime) and v.tzinfo is None:
            row[k] = v.replace(tzinfo=UTC)
    return row
