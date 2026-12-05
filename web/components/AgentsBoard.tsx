"use client";

import Link from "next/link";
import { AgentStatusBadge, AgentTag, PlatformNote, SpendBar } from "@/components/AgentBits";
import { Agent, fmt, Run } from "@/lib/api";

/** One card per agent session: what it is doing, what it has spent, how far it got. */
export default function AgentsBoard({ run, agents }: { run: Run; agents: Agent[] }) {
  const platform = agents[0]?.platform;
  return (
    <div className="panel" data-testid="agents-board">
      <div className="row" style={{ marginBottom: 10 }}>
        <h2 style={{ margin: 0 }}>Agents</h2>
        {platform && <PlatformNote platform={platform} />}
        <span className="spacer" />
        {run.split && (
          <span className="muted small" data-testid="split-info">
            Agents see {run.split.dev_items} dev item(s); the winner is picked on {run.split.test_items} hidden
            test item(s).{run.split.overlap && " The set was too small to split: both are the same items."}
          </span>
        )}
      </div>
      {agents.length === 0 ? <p className="muted">No agents yet: they start after Gate 1.</p> : (
        <div className="agent-cards">
          {agents.map((a) => (
            <Link key={a.id} href={`/runs/${run.id}/agents/${a.id}`} className="agent-card" data-testid="agent-card"
              data-candidate={a.candidate_id || "researcher"} data-status={a.status}>
              <div className="row">
                <AgentTag agent={a} />
                <span className="spacer" />
                {a.open_questions > 0 && <span className="badge warn" data-testid="agent-open-questions">
                  {a.open_questions} for you</span>}
                <AgentStatusBadge status={a.status} />
              </div>
              <SpendBar cost={a.cost_usd} budget={a.budget_usd} />
              {a.kind === "engineer" && (
                <div className="row small">
                  <span><strong data-testid="agent-submissions">{a.submissions}</strong> submission(s)</span>
                  <span className="spacer" />
                  <span className="muted">best dev {run.spec?.metric?.primary ?? "score"}</span>
                  <strong data-testid="agent-best-dev">{fmt(a.best_dev)}</strong>
                </div>
              )}
              <div className="agent-last small muted">{a.last_message || "…"}</div>
            </Link>
          ))}
        </div>
      )}
    </div>
  );
}
