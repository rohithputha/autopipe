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
    gate_mode: "human" | "auto"; labels_dir?: string | null }) {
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
