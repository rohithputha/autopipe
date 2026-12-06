"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import YAML from "yaml";
import StateBadge from "@/components/StateBadge";
import { AgentHarness, AgentProvider, api, AuthStatus, RunListItem } from "@/lib/api";

function parseSpec(text: string): Record<string, unknown> | undefined {
  const t = text.trim();
  if (!t) return undefined;
  let v: unknown;
  try {
    v = t.startsWith("{") ? JSON.parse(t) : YAML.parse(t);
  } catch (e) {
    throw new Error(`Task spec is not valid YAML/JSON: ${(e as Error).message}`);
  }
  if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("Task spec must be a YAML/JSON mapping");
  return v as Record<string, unknown>;
}

export default function HomePage() {
  const router = useRouter();
  const [description, setDescription] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const [specText, setSpecText] = useState("");
  const [gateMode, setGateMode] = useState<"human" | "auto">("human");
  const [researchMode, setResearchMode] = useState<"catalog" | "agentic">("catalog");
  const [agentBudget, setAgentBudget] = useState("");
  const [provider, setProvider] = useState<AgentProvider>("claude");
  const [harness, setHarness] = useState<AgentHarness>("default");
  const [auth, setAuth] = useState<AuthStatus | null>(null);
  useEffect(() => {
    api.authStatus().then((a) => {
      setAuth(a);
      if (a.providers && !a.providers.claude && a.providers.chatgpt) setProvider("chatgpt");
    }).catch(() => setAuth(null));
  }, []);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [runs, setRuns] = useState<RunListItem[] | null>(null);

  useEffect(() => {
    api.listRuns().then(setRuns).catch(() => setRuns(null));
  }, []);

  async function submit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    try {
      if (!description.trim()) throw new Error("Describe the task.");
      if (files.length === 0) throw new Error("Pick at least one sample file.");
      const task_spec = parseSpec(specText);
      setBusy(`Uploading ${files.length} file(s)…`);
      const up = await api.upload(files);
      setBusy("Creating run…");
      const run = await api.createRun({
        description: description.trim(), data_dir: up.data_dir, task_spec, gate_mode: gateMode,
        research_mode: researchMode,
        agent_budget_usd: agentBudget && provider === "claude" ? Number(agentBudget) : null,
        ...(researchMode === "agentic" ? { agent_provider: provider, agent_harness: harness } : {}),
        labels_dir: up.labels_dir ?? undefined,
      });
      router.push(`/runs/${run.id}`);
    } catch (err) {
      setError((err as Error).message);
      setBusy(null);
    }
  }

  const totalMb = files.reduce((s, f) => s + f.size, 0) / 1e6;

  return (
    <div className="grid2" style={{ gridTemplateColumns: "3fr 2fr" }}>
      <form className="panel" onSubmit={submit} data-testid="new-run-form">
        <h1>New task</h1>
        <p className="muted">Describe what you want in plain English and upload sample data. AutoPipe drafts a spec,
          auto-labels an eval set for you to confirm, runs experiments and hands you the winning pipeline.</p>

        <label className="field">
          <span>Task description</span>
          <textarea data-testid="description" rows={4} value={description}
            placeholder="e.g. Find every empty facing on store shelf photos and draw a box around it."
            onChange={(e) => setDescription(e.target.value)} />
        </label>

        <label className="field">
          <span>Sample data</span>
          <input data-testid="file-input" type="file" multiple
            onChange={(e) => setFiles(Array.from(e.target.files ?? []))} />
          <div className="muted small" data-testid="file-summary">
            {files.length ? `${files.length} file(s), ${totalMb.toFixed(1)} MB` : "Videos, images, audio or documents. "}
            {!files.length && "A file named reference.json is treated as your own labels."}
          </div>
        </label>

        <label className="field">
          <span>Task spec <span className="muted" style={{ fontWeight: 400 }}>(optional, YAML or JSON)</span></span>
          <textarea data-testid="task-spec" className="mono" rows={8} value={specText}
            placeholder={"output:\n  type: detection\nmetric:\n  primary: map@0.5\nbudget:\n  gpu_hours: 2"}
            onChange={(e) => setSpecText(e.target.value)} />
        </label>

        <label className="field">
          <span>Gate mode</span>
          <select data-testid="gate-mode" value={gateMode} onChange={(e) => setGateMode(e.target.value as "human" | "auto")}>
            <option value="human">human – I confirm eval labels and approve the winner</option>
            <option value="auto">auto – unattended (no human gates)</option>
          </select>
        </label>

        <label className="field">
          <span>Research</span>
          <select data-testid="research-mode" value={researchMode}
            onChange={(e) => setResearchMode(e.target.value as "catalog" | "agentic")}>
            <option value="catalog">catalog – built-in candidate pipelines (offline)</option>
            <option value="agentic" disabled={auth !== null && !auth.agentic_available}>
              agents – a Researcher and one Engineer agent per approach write real code</option>
          </select>
          {auth && !auth.agentic_available && (
            <div className="muted small" data-testid="agentic-needs-sign-in">
              Agents need a sign-in: run <code>{auth.sign_in_command}</code> on the server machine, or use
              {" "}<strong>Continue with ChatGPT</strong> at the top
              {auth.offline ? ", and unset AUTOPIPE_OFFLINE" : ""}, then reload.</div>)}
        </label>
        {researchMode === "agentic" && (
          <label className="field">
            <span>Agents run on</span>
            <select data-testid="agent-provider" value={provider}
              onChange={(e) => { setProvider(e.target.value as AgentProvider); setHarness("default"); }}>
              <option value="claude" disabled={!!auth?.providers && !auth.providers.claude}>
                Claude – Managed Agents, billed to your Console organization</option>
              <option value="chatgpt" disabled={!!auth?.providers && !auth.providers.chatgpt}>
                ChatGPT plan – {auth?.chatgpt?.email || "Continue with ChatGPT first"}; commands run on this machine</option>
            </select>
            <select data-testid="agent-harness" value={harness} style={{ marginTop: 6 }}
              onChange={(e) => setHarness(e.target.value as AgentHarness)}>
              <option value="default">Harness: default ({provider === "claude" ? "Managed Agents"
                : auth?.harnesses?.hermes.available ? "Hermes" : "built-in loop"})</option>
              {provider === "claude" && <option value="managed">Harness: Claude Managed Agents (Anthropic cloud)</option>}
              <option value="hermes" disabled={!auth?.harnesses?.hermes.available}>
                Harness: Hermes Agent, on this machine{auth?.harnesses?.hermes.available ? "" : " (not set up)"}</option>
              {provider === "chatgpt" && <option value="loop">Harness: AutoPipe&apos;s built-in loop</option>}
            </select>
            {harness === "hermes" && auth?.harnesses && !auth.harnesses.hermes.available && (
              <div className="muted small" data-testid="hermes-how">{auth.harnesses.hermes.how}</div>)}
            {provider === "chatgpt" && <div className="muted small">Uses your ChatGPT plan&apos;s limits (and any
              per-app limit you set), not API dollars. Each agent gets a block of model calls and asks for more.</div>}
          </label>
        )}
        {researchMode === "agentic" && provider === "claude" && (
          <label className="field">
            <span>Budget per Engineer agent (USD, optional)</span>
            <input type="number" min={0.5} step={0.5} data-testid="agent-budget" value={agentBudget}
              onChange={(e) => setAgentBudget(e.target.value)} placeholder="split" />
            <div className="muted small">Default: 90% of the task&apos;s API budget, split evenly. Agents pause at
              their limit and ask you for more.</div>
          </label>
        )}

        {error && <div className="error" data-testid="form-error">{error}</div>}
        <div className="row">
          <button className="btn-primary" type="submit" disabled={!!busy} data-testid="submit-run">
            {busy ?? "Start run"}
          </button>
        </div>
      </form>

      <div className="panel">
        <h2>Recent runs</h2>
        {runs === null && <p className="muted">Could not reach the API.</p>}
        {runs && runs.length === 0 && <p className="muted">No runs yet.</p>}
        {runs && runs.length > 0 && (
          <table data-testid="run-list">
            <tbody>
              {runs.map((r) => (
                <tr key={r.id}>
                  <td>
                    <Link href={`/runs/${r.id}`}>{r.description.slice(0, 60) || r.id}</Link>
                    <div className="muted small">{r.id}</div>
                  </td>
                  <td><StateBadge state={r.state} /></td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
      </div>
    </div>
  );
}
