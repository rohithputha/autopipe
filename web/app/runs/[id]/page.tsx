"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useState } from "react";
import AgentsBoard from "@/components/AgentsBoard";
import Decisions from "@/components/Decisions";
import Gate1 from "@/components/Gate1";
import Gate2 from "@/components/Gate2";
import Leaderboard from "@/components/Leaderboard";
import StateBadge from "@/components/StateBadge";
import {
  Agent, AgentMessage, api, asText, exportUrl, fmt, Gate1Summary, LeaderboardRow, Run, RunEvent, STATE_ORDER, TERMINAL_STATES,
} from "@/lib/api";
import { usePoll } from "@/lib/usePoll";

function Progress({ run }: { run: Run }) {
  const idx = STATE_ORDER.indexOf(run.state);
  return (
    <div className="progress-steps" title={run.state}>
      {STATE_ORDER.map((s, i) => (
        <div key={s} title={s} className={run.state === "completed" || i < idx ? "done" : i === idx ? "current" : ""} />
      ))}
    </div>
  );
}

function BudgetBar({ label, used, limit, unit }: { label: string; used: number; limit?: number; unit: string }) {
  const pct = limit ? Math.min(100, (used / limit) * 100) : 0;
  return (
    <div className="budget-item" data-testid={`budget-${label.toLowerCase().replace(/\s+/g, "-")}`}>
      <div className="row small">
        <span>{label}</span><span className="spacer" />
        <span className="muted">{fmt(used, 2)} / {limit !== undefined ? fmt(limit, 2) : "∞"} {unit}</span>
      </div>
      <div className={`bar ${limit && used > limit ? "over" : ""}`}><div style={{ width: `${pct}%` }} /></div>
    </div>
  );
}

function Budget({ run }: { run: Run }) {
  const b = run.spec?.budget ?? {};
  const u = run.usage ?? {};
  return (
    <div className="panel" data-testid="budget">
      <h2>Budget</h2>
      <BudgetBar label="GPU hours" used={(u.gpu_seconds ?? 0) / 3600} limit={b.gpu_hours} unit="h" />
      <BudgetBar label="API spend" used={u.api_usd ?? 0} limit={b.api_usd} unit="$" />
      <BudgetBar label="Wall clock" used={(u.wall_clock_s ?? 0) / 3600} limit={b.wall_clock_hours} unit="h" />
    </div>
  );
}

function SpecSummary({ run }: { run: Run }) {
  const s = run.spec;
  return (
    <div className="panel" data-testid="spec-summary">
      <h2>Task spec</h2>
      {!s ? <p className="muted">Not drafted yet.</p> : (
        <dl className="kv">
          <dt>Title</dt><dd>{s.title ?? s.task_id}</dd>
          <dt>Modality</dt><dd>{s.modality}</dd>
          <dt>Output</dt><dd>{s.output?.type}{s.output?.labels?.length ? `: ${s.output.labels.join(", ")}` : ""}</dd>
          <dt>Metric</dt><dd>{s.metric?.primary}
            {s.metric?.min_acceptable != null && <span className="muted"> (min {s.metric.min_acceptable})</span>}
            {s.metric?.secondary?.length ? <span className="muted"> + {s.metric.secondary.join(", ")}</span> : null}</dd>
          {s.constraints && <><dt>Constraints</dt><dd className="small">{Object.entries(s.constraints)
            .filter(([, v]) => v != null).map(([k, v]) => `${k}=${v}`).join(", ") || "—"}</dd></>}
          {run.eval_version && <><dt>Eval</dt><dd>{run.eval_version}
            {run.eval_summary?.agreement != null && <span className="muted"> (agreement {(run.eval_summary.agreement * 100).toFixed(0)}%)</span>}</dd></>}
        </dl>
      )}
      {run.spec_questions.length > 0 && (<>
        <h3 style={{ marginTop: 12 }}>Agent questions</h3>
        <ul data-testid="spec-questions">{run.spec_questions.map((q, i) => <li key={i}>{asText(q)}</li>)}</ul>
      </>)}
      {run.spec_assumptions.length > 0 && (<>
        <h3 style={{ marginTop: 12 }}>Assumptions</h3>
        <ul data-testid="spec-assumptions">{run.spec_assumptions.map((q, i) => <li key={i}>{asText(q)}</li>)}</ul>
      </>)}
    </div>
  );
}

function Timeline({ events }: { events: RunEvent[] }) {
  return (
    <div className="panel">
      <h2>Timeline</h2>
      {events.length === 0 ? <p className="muted">Waiting for events…</p> : (
        <ul className="timeline" data-testid="timeline">
          {[...events].reverse().map((e) => (
            <li key={e.id} data-testid="timeline-event">
              <span className="ts">{new Date(e.ts.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(e.ts) ? e.ts : e.ts + "Z")
                .toLocaleTimeString()}</span>
              <span className="kind">{e.kind}</span>
              <span>{e.message}</span>
            </li>
          ))}
        </ul>
      )}
    </div>
  );
}

export default function RunPage() {
  const { id } = useParams<{ id: string }>();
  const [run, setRun] = useState<Run | null>(null);
  const [events, setEvents] = useState<RunEvent[]>([]);
  const [rows, setRows] = useState<LeaderboardRow[] | null>(null);
  const [gate1Summary, setGate1Summary] = useState<Gate1Summary | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [stopping, setStopping] = useState(false);
  const [agents, setAgents] = useState<Agent[]>([]);
  const [questions, setQuestions] = useState<AgentMessage[]>([]);

  const terminal = run ? TERMINAL_STATES.includes(run.state) : false;

  const refreshRun = useCallback(async () => {
    try {
      setRun(await api.run(id));
      setError(null);
    } catch (e) {
      setError((e as Error).message);
    }
  }, [id]);

  usePoll(refreshRun, 1500, !terminal, [id]);

  usePoll(async () => {
    const after = events.length ? events[events.length - 1].id : 0;
    const fresh = await api.events(id, after);
    if (fresh.length) setEvents((ev) => [...ev, ...fresh.filter((f) => !ev.some((x) => x.id === f.id))]);
  }, 1500, !terminal, [id]);

  usePoll(async () => setRows(await api.leaderboard(id)), 3000, !terminal, [id]);

  const agentic = run?.research_mode === "agentic";
  const refreshAgents = useCallback(async () => {
    const [a, q] = await Promise.all([api.agents(id), api.questions(id, "open")]);
    setAgents(a);
    setQuestions(q);
  }, [id]);
  usePoll(refreshAgents, 1500, agentic && !terminal, [id, agentic]);
  usePoll(refreshAgents, 1e9, agentic && terminal, [id, agentic]);

  // one final refresh of the feeds once the run reaches a terminal state
  usePoll(async () => {
    const after = events.length ? events[events.length - 1].id : 0;
    const fresh = await api.events(id, after);
    if (fresh.length) setEvents((ev) => [...ev, ...fresh.filter((f) => !ev.some((x) => x.id === f.id))]);
    setRows(await api.leaderboard(id));
  }, 1e9, terminal, [id]);

  async function stop() {
    if (!confirm("Stop this run?")) return;
    setStopping(true);
    try { setRun(await api.stop(id)); } catch (e) { setError((e as Error).message); } finally { setStopping(false); }
  }

  if (!run) return error ? <div className="error">{error}</div> : <p className="muted">Loading run…</p>;

  const hasReport = terminal || run.state === "packaging";

  return (
    <div data-testid="run-page" data-run-id={run.id} data-state={run.state}>
      <div className="panel">
        <div className="row">
          <div>
            <h1>{run.spec?.title ?? "Run"} <span className="muted small">{run.id}</span></h1>
            <div className="muted">{run.description}</div>
          </div>
          <span className="spacer" />
          <StateBadge state={run.state} />
          {!terminal && <button className="btn-danger" data-testid="stop-run" disabled={stopping} onClick={stop}>Stop</button>}
          {terminal && <Link className="btn" href={`/runs/${run.id}/report`} data-testid="open-report">Report</Link>}
          {run.has_export && <a className="btn btn-primary" href={exportUrl(run.id)} data-testid="export-link">Export</a>}
        </div>
        <Progress run={run} />
        {run.error && <div className="error" data-testid="run-error">{run.error}</div>}
        {run.stop_reason && <div className="notice" data-testid="stop-reason">Experiments stopped: {run.stop_reason}</div>}
        {error && <div className="error">{error}</div>}
        {hasReport && !terminal && <div className="muted small">Packaging the winning pipeline…</div>}
      </div>

      {gate1Summary && (
        <div className="notice" data-testid="gate1-summary">
          Gate 1 submitted: {gate1Summary.accepted} accepted, {gate1Summary.fixed} fixed, {gate1Summary.rejected} rejected —
          agreement <strong data-testid="gate1-agreement">{(gate1Summary.agreement * 100).toFixed(0)}%</strong>
          {gate1Summary.agreement < 0.8 && " (below 80 %: the spec is being revised and items re-labelled)"}
        </div>
      )}

      {run.state === "awaiting_gate1" && (
        <Gate1 key={run.id} runId={run.id}
          onSubmitted={(s) => { setGate1Summary(s); refreshRun(); }} />
      )}
      {run.state === "awaiting_gate2" && <Gate2 runId={run.id} onDone={refreshRun} />}

      {agentic && <Decisions runId={run.id} questions={questions} agents={agents} onChange={refreshAgents} />}
      {agentic && <AgentsBoard run={run} agents={agents} />}

      <div className="grid2">
        <SpecSummary run={run} />
        <Budget run={run} />
      </div>
      <Leaderboard rows={rows} winnerId={run.winner_experiment_id} metric={run.spec?.metric?.primary} />
      <Timeline events={events} />
    </div>
  );
}
