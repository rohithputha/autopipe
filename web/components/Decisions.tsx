"use client";

import Link from "next/link";
import { useState } from "react";
import { AgentTag, onChatGPTPlan } from "@/components/AgentBits";
import { Agent, AgentMessage, api, parseTs } from "@/lib/api";

/** Everything agents are waiting on a person for: questions and budget requests. Answered in place. */
export default function Decisions({ runId, questions, agents, onChange }: {
  runId: string; questions: AgentMessage[]; agents: Agent[]; onChange: () => void;
}) {
  if (questions.length === 0) return null;
  const byId = Object.fromEntries(agents.map((a) => [a.id, a]));
  return (
    <div className="panel decisions" data-testid="decisions">
      <h2>Waiting for you <span className="badge warn">{questions.length}</span></h2>
      <p className="muted small" style={{ marginTop: -6 }}>
        The agents below are blocked until you answer. Other agents keep working.
      </p>
      {questions.map((q) => (
        <DecisionCard key={q.id} runId={runId} q={q} agent={byId[q.agent_id]} onChange={onChange} />
      ))}
    </div>
  );
}

function DecisionCard({ runId, q, agent, onChange }: {
  runId: string; q: AgentMessage; agent?: Agent; onChange: () => void;
}) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const isBudget = q.data?.type === "budget";
  const [budget, setBudget] = useState(() => agent ? String(Math.ceil(agent.budget_usd * 2)) : "");

  async function act(fn: () => Promise<unknown>) {
    setBusy(true);
    setError(null);
    try { await fn(); onChange(); } catch (e) { setError((e as Error).message); } finally { setBusy(false); }
  }

  const asked = parseTs(q.ts);
  return (
    <div className="decision" data-testid="decision" data-kind={isBudget ? "budget" : "question"}>
      <div className="row">
        {agent && <AgentTag agent={agent} />}
        <strong>{isBudget ? "Budget request" : "Question"}</strong>
        <span className="muted small">{asked ? asked.toLocaleTimeString() : ""}</span>
        <span className="spacer" />
        {agent && <Link className="small" href={`/runs/${runId}/agents/${agent.id}`}>open thread</Link>}
      </div>
      <div className="decision-text" data-testid="decision-text">{q.text}</div>
      {q.data?.context && <div className="muted small">{q.data.context}</div>}
      {isBudget && agent && onChatGPTPlan(agent.platform) ? (
        <div className="row">
          <span className="small">Used {agent.model_calls ?? 0} model calls on your ChatGPT plan.</span>
          <button className="btn-primary" disabled={busy} data-testid="raise-budget"
            onClick={() => act(() => api.raiseBudget(runId, agent.id, agent.budget_usd))}>Allow more and continue</button>
          <span className="muted small">If your plan&apos;s limit was reached, continue once it has reset.</span>
        </div>
      ) : isBudget && agent ? (
        <div className="row">
          <span className="small">Spent ${agent.cost_usd.toFixed(2)} of ${agent.budget_usd.toFixed(2)}. New limit $</span>
          <input type="number" min={agent.cost_usd + 0.5} step={0.5} value={budget} data-testid="budget-input"
            onChange={(e) => setBudget(e.target.value)} />
          <button className="btn-primary" disabled={busy || !budget} data-testid="raise-budget"
            onClick={() => act(() => api.raiseBudget(runId, agent.id, Number(budget)))}>Raise and continue</button>
          <span className="muted small">or leave it: the agent stops when the run ends.</span>
        </div>
      ) : (
        <>
          {!!q.data?.options?.length && (
            <div className="row">
              {q.data.options.map((o) => (
                <button key={o} className="btn-sm" disabled={busy} data-testid="decision-option"
                  onClick={() => act(() => api.answer(runId, q.id, o))}>{o}</button>
              ))}
            </div>
          )}
          <div className="row">
            <input type="text" placeholder="Answer in your own words…" value={text} data-testid="decision-answer"
              onChange={(e) => setText(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && text.trim()) act(() => api.answer(runId, q.id, text.trim())); }}
              style={{ flex: 1, width: "auto" }} />
            <button className="btn-primary" disabled={busy || !text.trim()} data-testid="send-answer"
              onClick={() => act(() => api.answer(runId, q.id, text.trim()))}>Answer</button>
          </div>
        </>
      )}
      {error && <div className="error">{error}</div>}
    </div>
  );
}
