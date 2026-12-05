import type { Agent, AgentStatus } from "@/lib/api";

const STATUS: Record<AgentStatus, { label: string; cls: string }> = {
  starting: { label: "starting", cls: "" },
  running: { label: "working", cls: "" },
  waiting_human: { label: "waiting for you", cls: "warn" },
  budget_paused: { label: "paused: budget", cls: "warn" },
  finished: { label: "finished", cls: "ok" },
  failed: { label: "failed", cls: "bad" },
  stopped: { label: "stopped", cls: "gray" },
};

export function AgentStatusBadge({ status }: { status: AgentStatus }) {
  const s = STATUS[status] ?? { label: status, cls: "" };
  return <span className={`badge ${s.cls}`} data-testid="agent-status" data-status={status}>{s.label}</span>;
}

const COLORS = ["#2f5bea", "#18794e", "#b25e09", "#8e44ad", "#c0362c", "#0e7c86"];

function hash(s: string): number {
  let h = 0;
  for (const c of s) h = (h * 31 + c.charCodeAt(0)) >>> 0;
  return h;
}

/** Short coloured tag that identifies an agent everywhere it appears. */
export function AgentTag({ agent }: { agent: Pick<Agent, "kind" | "candidate_id"> }) {
  const name = agent.kind === "researcher" ? "Researcher" : agent.candidate_id.replace(/^cand_/, "");
  const color = agent.kind === "researcher" ? "#475467" : COLORS[hash(agent.candidate_id) % COLORS.length];
  return <span className="agent-tag" style={{ background: color }} title={agent.candidate_id || "researcher"}>{name}</span>;
}

export function SpendBar({ cost, budget }: { cost: number; budget: number }) {
  const pct = budget > 0 ? Math.min(100, (cost / budget) * 100) : 0;
  return (
    <div className="spend" data-testid="agent-spend">
      <div className={`bar ${cost >= budget ? "over" : ""}`}><div style={{ width: `${pct}%` }} /></div>
      <span className="small muted">${cost.toFixed(2)} / ${budget.toFixed(2)}</span>
    </div>
  );
}

export function PlatformNote({ platform }: { platform: string }) {
  if (platform !== "scripted") return null;
  return (
    <span className="badge gray" data-testid="scripted-note"
      title="Fixed Python scripts that call the same tools, used for demos and tests. Not Claude.">
      scripted demo, not Claude
    </span>
  );
}
