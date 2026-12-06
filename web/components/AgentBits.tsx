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

/** What an agent has used: dollars on Claude, model calls on a ChatGPT plan (which has no per-call price). */
export function AgentSpend({ agent }: { agent: Agent }) {
  if (onChatGPTPlan(agent.platform)) {
    const used = agent.model_calls ?? 0, max = agent.max_calls ?? 0;
    const pct = max > 0 ? Math.min(100, (used / max) * 100) : 0;
    return (
      <div className="spend" data-testid="agent-spend" data-unit="calls">
        <div className={`bar ${max && used >= max ? "over" : ""}`}><div style={{ width: `${pct}%` }} /></div>
        <span className="small muted" title="Billed to your ChatGPT plan, not per call">
          {used}{max ? ` / ${max}` : ""} model calls · ChatGPT plan</span>
      </div>
    );
  }
  return <SpendBar cost={agent.cost_usd} budget={agent.budget_usd} />;
}

/** ChatGPT-plan platforms meter model calls, not dollars ("chatgpt" loop, "hermes-chatgpt"). */
export function onChatGPTPlan(platform: string): boolean {
  return platform === "chatgpt" || platform.endsWith("-chatgpt");
}

export function PlatformNote({ platform }: { platform: string }) {
  if (platform.startsWith("hermes-")) {
    const gpt = platform.endsWith("chatgpt");
    return <span className="badge gray" data-testid="hermes-note"
      title={`Hermes Agent running on this machine, calling ${gpt ? "OpenAI models with your ChatGPT sign-in" : "Claude with your Claude credentials"} through AutoPipe's local proxy${gpt ? "" : "; spend is estimated from token usage"}`}>
      Hermes · {gpt ? "ChatGPT plan" : "Claude"}</span>;
  }
  if (platform === "chatgpt") {
    return <span className="badge gray" data-testid="chatgpt-note"
      title="A local agent loop calling OpenAI models with your ChatGPT sign-in; commands run on this machine">
      ChatGPT plan</span>;
  }
  if (platform !== "scripted") return null;
  return (
    <span className="badge gray" data-testid="scripted-note"
      title="Fixed Python scripts that call the same tools, used for demos and tests. Not Claude.">
      scripted demo, not Claude
    </span>
  );
}
