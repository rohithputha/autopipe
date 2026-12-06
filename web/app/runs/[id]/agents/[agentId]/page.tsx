"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useCallback, useState } from "react";
import { AgentSpend, AgentStatusBadge, AgentTag, onChatGPTPlan, PlatformNote } from "@/components/AgentBits";
import Decisions from "@/components/Decisions";
import {
  Agent, AgentMessage, api, fmt, parseTs, Run, Submission, TERMINAL_STATES,
} from "@/lib/api";
import { usePoll } from "@/lib/usePoll";

type Item =
  | { t: number; type: "msg"; m: AgentMessage }
  | { t: number; type: "sub"; s: Submission };

const ACTIVE_RUN = ["researching", "experimenting"];

function time(d: Date | null) {
  return d ? d.toLocaleTimeString() : "";
}

function Receipt({ m }: { m: AgentMessage }) {
  if (m.status === "pending") return <span className="receipt" data-testid="receipt">queued: delivered at the agent&apos;s next step</span>;
  if (m.status === "delivered") return <span className="receipt ok" data-testid="receipt">✓ delivered</span>;
  return <span className="receipt bad" data-testid="receipt">not delivered{m.answer ? `: ${m.answer}` : ""}</span>;
}

function MessageItem({ m, agent }: { m: AgentMessage; agent: Agent }) {
  const ts = time(parseTs(m.ts));
  if (m.direction === "to_agent") {
    const text = m.kind === "interrupt" ? "Interrupted the agent."
      : m.kind === "budget" ? (m.data?.calls ? "Granted more model calls."
        : `Raised the budget to $${(m.data?.budget_usd ?? 0).toFixed(2)}.`) : m.text;
    return (
      <div className="thread-item from-user" data-testid="thread-user" data-kind={m.kind}>
        <div className="who">You <span className="muted small">{ts}</span></div>
        <div className="bubble user">{text}</div>
        <Receipt m={m} />
      </div>
    );
  }
  if (m.kind === "question") {
    return (
      <div className="thread-item" data-testid="thread-question" data-status={m.status}>
        <div className="who"><AgentTag agent={agent} /> asked <span className="muted small">{ts}</span></div>
        <div className="bubble question">{m.text}
          {m.data?.context && <div className="muted small">{m.data.context}</div>}</div>
        {m.status === "answered" && <div className="answer" data-testid="thread-answer">↳ {m.answer}
          <span className="muted small"> {time(parseTs(m.answered_at))}</span></div>}
        {m.status === "expired" && <div className="answer muted">↳ {m.answer || "no answer"}</div>}
        {m.status === "open" && <div className="answer warn">waiting for you (answer it at the top of this page)</div>}
      </div>
    );
  }
  return (
    <div className="thread-item" data-testid="thread-note">
      <div className="who"><AgentTag agent={agent} /> <span className="muted small">{ts}</span></div>
      <div className="bubble agent">{m.text}</div>
    </div>
  );
}

function SubmissionItem({ s, metric }: { s: Submission; metric?: string }) {
  const failed = s.status === "failed";
  const dev = s.dev?.primary;
  const failure = failed ? (s.notes.split("FAILED:")[1] || "").trim() : "";
  return (
    <div className={`thread-item submission ${failed ? "failed" : ""}`} data-testid="thread-submission"
      data-status={s.status}>
      <div className="who">
        <strong>Submission #{s.submission}</strong>
        <span className="muted small">{time(parseTs(s.finished_at || s.started_at))}</span>
        {s.status === "running" ? <span className="badge">scoring…</span>
          : failed ? <span className="badge bad">failed</span>
            : <span className="badge ok" data-testid="submission-dev">dev {metric ?? "score"} {fmt(dev)}</span>}
        {s.dev_constraint_violations.map((v) => <span key={v} className="badge bad">{v}</span>)}
        {s.test_revealed && s.test_primary != null && (
          <span className="badge gray" title="Hidden test split, revealed at Gate 2">test {fmt(s.test_primary)}</span>)}
        <span className="spacer" />
        <code className="muted small" title="code hash">{s.code_hash.slice(0, 8)}</code>
      </div>
      <div className="small"><span className="muted">Hypothesis · </span>{s.hypothesis || "—"}</div>
      {s.dev && !failed && (
        <div className="small muted">
          {["precision", "recall", "latency_per_minute_s", "n_errors"].filter((k) => s.dev![k] != null)
            .map((k) => `${k.replace(/_/g, " ")} ${fmt(s.dev![k])}`).join(" · ")}
        </div>
      )}
      {failure && <pre className="failure">{failure.slice(0, 1500)}</pre>}
    </div>
  );
}

export default function AgentThread() {
  const { id, agentId } = useParams<{ id: string; agentId: string }>();
  const [run, setRun] = useState<Run | null>(null);
  const [agents, setAgents] = useState<Agent[]>([]);
  const [msgs, setMsgs] = useState<AgentMessage[]>([]);
  const [subs, setSubs] = useState<Submission[]>([]);
  const [open, setOpen] = useState<AgentMessage[]>([]);
  const [text, setText] = useState("");
  const [budget, setBudget] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    const [r, a, m, s, q] = await Promise.all([api.run(id), api.agents(id), api.agentMessages(id, agentId),
      api.agentSubmissions(id, agentId), api.questions(id, "open")]);
    setRun(r); setAgents(a); setMsgs(m); setSubs(s); setOpen(q.filter((x) => x.agent_id === agentId));
  }, [id, agentId]);

  const terminal = run ? TERMINAL_STATES.includes(run.state) : false;
  usePoll(refresh, 1500, !terminal, [id, agentId]);

  const agent = agents.find((a) => a.id === agentId);
  if (!run || !agent) return error ? <div className="error">{error}</div> : <p className="muted">Loading…</p>;

  const canSteer = ACTIVE_RUN.includes(run.state) && !["failed", "stopped"].includes(agent.status);

  async function act(fn: () => Promise<unknown>, after?: () => void) {
    setBusy(true); setError(null);
    try { await fn(); after?.(); await refresh(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  const items: Item[] = [
    ...msgs.map((m) => ({ t: parseTs(m.ts)?.getTime() ?? 0, type: "msg" as const, m })),
    ...subs.map((s) => ({ t: parseTs(s.started_at)?.getTime() ?? 0, type: "sub" as const, s })),
  ].sort((a, b) => a.t - b.t);

  return (
    <div data-testid="agent-thread" data-status={agent.status}>
      <div className="row" style={{ marginBottom: 8 }}>
        <Link href={`/runs/${id}`}>← {run.spec?.title ?? "Run"}</Link>
      </div>
      <div className="panel">
        <div className="row">
          <AgentTag agent={agent} />
          <h1 style={{ margin: 0 }}>{agent.kind === "researcher" ? "Researcher" : agent.candidate_id}</h1>
          <AgentStatusBadge status={agent.status} />
          <PlatformNote platform={agent.platform} />
          <span className="spacer" />
          {agent.trace_url && <a className="btn" href={agent.trace_url} target="_blank" rel="noreferrer">Full trace ↗</a>}
          {canSteer && agent.status !== "finished" && (
            <button disabled={busy} data-testid="interrupt-agent" onClick={() => act(() => api.interrupt(id, agentId))}>
              Interrupt</button>)}
        </div>
        <div className="grid3" style={{ marginTop: 12 }}>
          <div><div className="muted small">Spend</div><AgentSpend agent={agent} /></div>
          <div><div className="muted small">Submissions</div><strong>{agent.submissions}</strong></div>
          <div><div className="muted small">Best dev {run.spec?.metric?.primary}</div><strong>{fmt(agent.best_dev)}</strong></div>
        </div>
        {run.candidates.find((c) => c.id === agent.candidate_id)?.description && (
          <p className="small" style={{ marginBottom: 0 }}><span className="muted">Brief · </span>
            {run.candidates.find((c) => c.id === agent.candidate_id)?.description}</p>
        )}
      </div>

      <Decisions runId={id} questions={open} agents={agents} onChange={refresh} />

      <div className="panel">
        <h2>Thread</h2>
        {items.length === 0 ? <p className="muted">Nothing yet.</p> : (
          <div className="thread" data-testid="thread">
            {items.map((it) => it.type === "msg"
              ? <MessageItem key={`m${it.m.id}`} m={it.m} agent={agent} />
              : <SubmissionItem key={`s${it.s.experiment_id}`} s={it.s} metric={run.spec?.metric?.primary} />)}
          </div>
        )}
        <div className="muted small" style={{ marginTop: 8 }}>
          Dev scores are what the agent sees. Hidden test scores appear here after the run reaches Gate 2.
        </div>
      </div>

      <div className="panel composer">
        {canSteer ? (<>
          <textarea rows={3} placeholder="Steer, add context, or ask why…" value={text} data-testid="steer-text"
            onChange={(e) => setText(e.target.value)} />
          <div className="row">
            <span className="muted small">
              {agent.status === "finished"
                ? "This agent has finished; a message restarts it while the run is still experimenting."
                : "Delivered at the agent's next step. Use Interrupt to stop what it is doing now."}
            </span>
            <span className="spacer" />
            <button className="btn-primary" disabled={busy || !text.trim()} data-testid="send-steer"
              onClick={() => act(() => api.sendMessage(id, agentId, text.trim()), () => setText(""))}>Send</button>
          </div>
          {onChatGPTPlan(agent.platform) ? (
          <div className="row" style={{ marginTop: 10 }}>
            <span className="small">Model calls: {agent.model_calls ?? 0} of {agent.max_calls ?? "?"} (ChatGPT plan)</span>
            <button disabled={busy} data-testid="thread-raise-budget"
              onClick={() => act(() => api.raiseBudget(id, agentId, agent.budget_usd))}>Allow more calls</button>
          </div>
          ) : (
          <div className="row" style={{ marginTop: 10 }}>
            <span className="small">Session budget: raise to $</span>
            <input type="number" min={agent.cost_usd + 0.5} step={0.5} value={budget}
              placeholder={String(Math.ceil(agent.budget_usd * 2))} onChange={(e) => setBudget(e.target.value)}
              data-testid="thread-budget-input" />
            <button disabled={busy || !budget} data-testid="thread-raise-budget"
              onClick={() => act(() => api.raiseBudget(id, agentId, Number(budget)), () => setBudget(""))}>Raise</button>
          </div>
          )}
        </>) : (
          <p className="muted" style={{ margin: 0 }} data-testid="steer-closed">
            {ACTIVE_RUN.includes(run.state) ? `This agent is ${agent.status}.`
              : `The run is ${run.state.replace(/_/g, " ")}: agents no longer take input.`}
          </p>
        )}
        {error && <div className="error" data-testid="steer-error">{error}</div>}
      </div>
    </div>
  );
}
