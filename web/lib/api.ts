// Thin client for the AutoPipe platform API.

export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000").replace(/\/$/, "");

export type RunState =
  | "created" | "profiling" | "spec_drafted" | "eval_drafted" | "awaiting_gate1" | "eval_frozen"
  | "researching" | "experimenting" | "awaiting_gate2" | "packaging" | "completed"
  | "failed" | "budget_exceeded" | "stopped";

export const TERMINAL_STATES: RunState[] = ["completed", "failed", "budget_exceeded", "stopped"];

export const STATE_ORDER: RunState[] = [
  "created", "profiling", "spec_drafted", "eval_drafted", "awaiting_gate1", "eval_frozen",
  "researching", "experimenting", "awaiting_gate2", "packaging", "completed",
];

export interface Budget { gpu_hours?: number; api_usd?: number; wall_clock_hours?: number }

export interface TaskSpec {
  task_id?: string;
  title?: string;
  description?: string;
  modality?: string;
  output?: { type?: string; labels?: string[] | null; schema?: Record<string, unknown> };
  metric?: { primary?: string; secondary?: string[]; min_acceptable?: number | null; higher_is_better?: boolean };
  constraints?: Record<string, unknown>;
  budget?: Budget;
  [k: string]: unknown;
}

export interface Usage { gpu_seconds?: number; api_usd?: number; wall_clock_s?: number }

export interface Run {
  id: string;
  state: RunState;
  description: string;
  task_id: string | null;
  gate_mode: "human" | "auto";
  data_dir: string;
  eval_version: number | null;
  spec: TaskSpec | null;
  profile: Record<string, unknown> | null;
  usage: Usage;
  winner_experiment_id: string | null;
  error: string | null;
  spec_questions: unknown[];
  spec_assumptions: unknown[];
  candidates: Array<{ id: string; family?: string; description?: string }>;
  rounds: Array<{ round: number; best?: number; analysis?: string }>;
  eval_summary: { n_items?: number; n_reviewed?: number; agreement?: number } | null;
  stop_reason: string | null;
  has_export: boolean;
  research_mode?: "catalog" | "agentic";
  split?: { dev_items: number; test_items: number; overlap: boolean } | null;
  created_at?: string;
  updated_at?: string;
}

export interface RunListItem {
  id: string; state: RunState; description: string; task_id: string | null; created_at?: string;
}

export interface RunEvent { id: number; ts: string; kind: string; message: string; data: unknown }

export interface LeaderboardRow {
  experiment_id: string;
  candidate_id: string;
  status: string;
  primary: number | null;
  precision: number | null;
  recall: number | null;
  constraint_violations: string[];
  latency_per_minute_s: number | null;
  api_usd: number | null;
  gpu_seconds: number | null;
  notes?: string;
  hypothesis?: string;
  parent_id?: string | null;
  split?: "eval" | "dev" | "test";
}

export interface LabelingTask {
  item_id: string;
  media_url: string;
  media_kind: "video" | "image" | "audio" | "corpus" | string;
  output_type: string;
  auto_labels: Record<string, unknown>;
  stratum: string;
  status: string;
}

export interface Labeling {
  state: RunState;
  spec?: TaskSpec;
  questions?: unknown[];
  tasks: LabelingTask[];
}

export interface Gate1Decision { item_id: string; action: "accept" | "fix" | "reject"; labels?: Record<string, unknown> }

export interface Gate1Summary { reviewed: number; accepted: number; fixed: number; rejected: number; agreement: number }

export interface Experiment {
  id: string;
  candidate_id: string;
  status: string;
  metrics_json: Record<string, number> | null;
  gpu_seconds: number;
  api_usd: number;
  notes: string;
}

export interface FailureCase {
  item_id: string; media?: string; stratum?: string; pred?: unknown; ref?: unknown; score?: number;
}

export interface Gate2Info {
  winner: Experiment | null;
  baseline: Experiment | null;
  beats_baseline: boolean;
  failure_cases: FailureCase[];
  notes: string[];
}

export type AgentStatus =
  "starting" | "running" | "waiting_human" | "budget_paused" | "finished" | "failed" | "stopped";

export interface Agent {
  id: string;
  candidate_id: string;
  kind: "researcher" | "engineer";
  platform: string;
  session_id: string | null;
  status: AgentStatus;
  budget_usd: number;
  cost_usd: number;
  submissions: number;
  best_dev: number | null;
  trace_url: string | null;
  last_message: string | null;
  open_questions: number;
  model_calls?: number | null; // plan-billed platforms (ChatGPT) meter model calls, not dollars
  max_calls?: number | null;
  created_at?: string;
  updated_at?: string;
}

export interface AgentMessage {
  id: number;
  agent_id: string;
  direction: "to_agent" | "from_agent";
  kind: "message" | "interrupt" | "budget" | "question" | "note";
  text: string;
  answer: string | null;
  status: "pending" | "delivered" | "failed" | "open" | "answered" | "expired";
  data: { type?: string; context?: string | null; options?: string[] | null; budget_usd?: number; calls?: boolean } | null;
  ts: string;
  answered_at: string | null;
  candidate_id?: string;
  agent_kind?: string;
}

export interface Submission {
  experiment_id: string;
  submission: number;
  status: string;
  hypothesis: string;
  notes: string;
  code_hash: string;
  started_at: string | null;
  finished_at: string | null;
  gpu_seconds: number;
  dev: Record<string, number> | null;
  dev_constraint_violations: string[];
  test_primary: number | null;
  test_revealed: boolean;
}

/** Timestamps from the API may lack a zone (SQLite): treat those as UTC. */
export function parseTs(ts: string | null | undefined): Date | null {
  if (!ts) return null;
  return new Date(ts.endsWith("Z") || /[+-]\d\d:?\d\d$/.test(ts) ? ts : ts + "Z");
}

export interface AuthStatus {
  signed_in: boolean;
  method: "api_key" | "auth_token" | "profile" | "federation" | "none";
  label: string;
  profile?: string;
  how?: string;
  offline: boolean;
  scripted_demo_agents: boolean;
  agentic_available: boolean;
  providers?: { claude: boolean; chatgpt: boolean };
  sign_in_command: string;
  chatgpt?: ChatGPTStatus;
  harnesses?: { managed: boolean; loop: boolean; hermes: { available: boolean; how?: string; home: string } };
}

export interface ChatGPTStatus {
  signed_in: boolean;
  email?: string;
  plan_usage?: boolean;
  pending?: boolean;
  label: string;
  how?: string;
  warning?: string;
  error?: string;
  usage_url?: string;
  sign_in_command: string;
}

export type AgentProvider = "claude" | "chatgpt";
export type AgentHarness = "default" | "managed" | "hermes" | "loop";

export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, { cache: "no-store", ...init });
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body && body.detail) msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
    } catch { /* not json */ }
    throw new ApiError(res.status, msg);
  }
  const ct = res.headers.get("content-type") || "";
  return (ct.includes("application/json") ? res.json() : res.text()) as Promise<T>;
}

const json = (body: unknown): RequestInit => ({
  method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body),
});

export const api = {
  upload(files: File[]) {
    const fd = new FormData();
    for (const f of files) fd.append("files", f, f.name);
    return req<{ upload_id: string; data_dir: string; labels_dir: string | null; files: string[] }>(
      "/uploads", { method: "POST", body: fd });
  },
  createRun(body: { description: string; data_dir: string; task_spec?: Record<string, unknown>;
    gate_mode: "human" | "auto"; labels_dir?: string | null; research_mode?: "catalog" | "agentic";
    agent_budget_usd?: number | null; agent_provider?: AgentProvider; agent_harness?: AgentHarness }) {
    return req<Run>("/runs", json(body));
  },
  listRuns: () => req<RunListItem[]>("/runs"),
  run: (id: string) => req<Run>(`/runs/${id}`),
  events: (id: string, after: number) => req<RunEvent[]>(`/runs/${id}/events?after=${after}`),
  leaderboard: (id: string) => req<LeaderboardRow[]>(`/runs/${id}/leaderboard`),
  labeling: (id: string) => req<Labeling>(`/runs/${id}/labeling`),
  gate1: (id: string, decisions: Gate1Decision[], force = false) =>
    req<{ summary: Gate1Summary; run: Run }>(`/runs/${id}/gate1`, json({ decisions, force })),
  gate2Info: (id: string) => req<Gate2Info>(`/runs/${id}/gate2`),
  gate2: (id: string, approve: boolean, note = "", experiment_id?: string) =>
    req<Run>(`/runs/${id}/gate2`, json({ approve, note, experiment_id })),
  stop: (id: string) => req<Run>(`/runs/${id}/stop`, { method: "POST" }),
  report: (id: string) => req<string>(`/runs/${id}/report`),
  authStatus: () => req<AuthStatus>("/auth/status"),
  chatgptStart: () => req<{ authorize_url: string; redirect_uri: string }>("/auth/chatgpt/start", { method: "POST" }),
  chatgptCancel: () => req<{ ok: boolean }>("/auth/chatgpt/cancel", { method: "POST" }),
  chatgptLogout: () => req<{ ok: boolean }>("/auth/chatgpt/logout", { method: "POST" }),
  agents: (id: string) => req<Agent[]>(`/runs/${id}/agents`),
  agentMessages: (id: string, agent: string) => req<AgentMessage[]>(`/runs/${id}/agents/${agent}/messages`),
  agentSubmissions: (id: string, agent: string) => req<Submission[]>(`/runs/${id}/agents/${agent}/submissions`),
  sendMessage: (id: string, agent: string, text: string) =>
    req<AgentMessage>(`/runs/${id}/agents/${agent}/message`, json({ text })),
  interrupt: (id: string, agent: string) =>
    req<AgentMessage>(`/runs/${id}/agents/${agent}/interrupt`, { method: "POST" }),
  raiseBudget: (id: string, agent: string, budget_usd: number) =>
    req<AgentMessage>(`/runs/${id}/agents/${agent}/budget`, json({ budget_usd })),
  questions: (id: string, status?: string) =>
    req<AgentMessage[]>(`/runs/${id}/questions${status ? `?status=${status}` : ""}`),
  answer: (id: string, qid: number, answer: string) =>
    req<AgentMessage>(`/runs/${id}/questions/${qid}/answer`, json({ answer })),
};

export const exportUrl = (id: string) => `${API_URL}/runs/${id}/export`;
export const mediaUrl = (runId: string, absPath: string) =>
  `${API_URL}/runs/${runId}/media?path=${encodeURIComponent(absPath)}`;
export const absUrl = (relative: string) => (/^https?:/.test(relative) ? relative : `${API_URL}${relative}`);

export function fmt(v: unknown, digits = 3): string {
  if (v === null || v === undefined) return "—";
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : v.toFixed(digits);
  return String(v);
}

export function asText(v: unknown): string {
  if (typeof v === "string") return v;
  if (v && typeof v === "object") {
    const o = v as Record<string, unknown>;
    for (const k of ["question", "text", "assumption", "message"]) if (typeof o[k] === "string") return o[k] as string;
  }
  return JSON.stringify(v);
}
