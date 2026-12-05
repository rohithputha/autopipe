"use client";

import { useEffect, useState } from "react";
import { api, Experiment, fmt, Gate2Info, mediaUrl } from "@/lib/api";

const SHOWN = ["primary", "precision", "recall", "latency_per_minute_s", "latency_p95_ms", "api_usd", "n_items", "n_errors"];

/** Scalar metrics only: agent-written candidates also carry dev metrics (nested) and a snapshot path. */
function metricKeys(w: Experiment | null, b: Experiment | null): string[] {
  const scalar = (e: Experiment | null) => Object.entries(e?.metrics_json ?? {})
    .filter(([, v]) => typeof v === "number").map(([k]) => k);
  const all = new Set([...scalar(w), ...scalar(b)]);
  return [...SHOWN.filter((k) => all.has(k)), ...[...all].filter((k) => !SHOWN.includes(k)).sort()];
}

export default function Gate2({ runId, onDone }: { runId: string; onDone: () => void }) {
  const [info, setInfo] = useState<Gate2Info | null>(null);
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => { api.gate2Info(runId).then(setInfo).catch((e) => setError((e as Error).message)); }, [runId]);

  async function decide(approve: boolean) {
    if (!approve && !note.trim() && !confirm("Reject without a note?")) return;
    setBusy(true);
    setError(null);
    try {
      await api.gate2(runId, approve, note, info?.winner?.id);
      onDone();
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  if (!info) return <div className="panel">{error ? <div className="error">{error}</div> : "Loading Gate 2…"}</div>;
  const { winner, baseline } = info;
  const keys = metricKeys(winner, baseline);

  return (
    <div className="panel" data-testid="gate2">
      <h2>Gate 2 — approve the winning pipeline</h2>
      <div className="row" style={{ marginBottom: 10 }}>
        {info.beats_baseline
          ? <span className="badge ok" data-testid="beats-baseline">beats baseline</span>
          : <span className="badge bad" data-testid="beats-baseline">does not beat baseline</span>}
      </div>
      <table data-testid="gate2-metrics">
        <thead>
          <tr><th>Metric</th>
            <th className="num">Winner<div className="small muted" style={{ textTransform: "none" }}>{winner?.candidate_id ?? "—"}</div></th>
            <th className="num">Baseline<div className="small muted" style={{ textTransform: "none" }}>{baseline?.candidate_id ?? "—"}</div></th>
          </tr>
        </thead>
        <tbody>
          {keys.map((k) => (
            <tr key={k}>
              <td>{k}</td>
              <td className="num">{fmt(winner?.metrics_json?.[k])}</td>
              <td className="num">{fmt(baseline?.metrics_json?.[k])}</td>
            </tr>
          ))}
          {(winner?.metrics_json as Record<string, unknown> | null)?.dev != null && (
            <tr data-testid="gate2-dev-row"><td>dev split primary <span className="muted small">(what the agent saw)</span></td>
              <td className="num">{fmt(((winner?.metrics_json as Record<string, unknown>).dev as Record<string, number>)?.primary)}</td>
              <td className="num">{fmt(((baseline?.metrics_json as Record<string, unknown> | null)?.dev as Record<string, number> | undefined)?.primary)}</td></tr>
          )}
          <tr><td>GPU seconds</td><td className="num">{fmt(winner?.gpu_seconds, 1)}</td><td className="num">{fmt(baseline?.gpu_seconds, 1)}</td></tr>
        </tbody>
      </table>
      {winner?.notes && <p className="small muted">{winner.notes}</p>}

      {info.notes.length > 0 && (
        <>
          <h3 style={{ marginTop: 14 }}>Notes</h3>
          <ul data-testid="gate2-notes">{info.notes.map((n, i) => <li key={i}>{n}</li>)}</ul>
        </>
      )}

      <h3 style={{ marginTop: 14 }}>Failure cases <span className="muted small">(lowest-scoring eval items)</span></h3>
      {info.failure_cases.length === 0 ? <p className="muted">None.</p> : (
        <table data-testid="failure-cases">
          <thead><tr><th>Item</th><th>Stratum</th><th className="num">Score</th><th>Prediction</th><th>Reference</th></tr></thead>
          <tbody>
            {info.failure_cases.map((f) => (
              <tr key={f.item_id}>
                <td>{f.media ? <a href={mediaUrl(runId, f.media)} target="_blank" rel="noreferrer">{f.item_id}</a> : f.item_id}</td>
                <td className="small">{f.stratum}</td>
                <td className="num">{fmt(f.score)}</td>
                <td><details><summary className="small">view</summary><pre className="small">{JSON.stringify(f.pred, null, 1)}</pre></details></td>
                <td><details><summary className="small">view</summary><pre className="small">{JSON.stringify(f.ref, null, 1)}</pre></details></td>
              </tr>
            ))}
          </tbody>
        </table>
      )}

      <label className="field" style={{ marginTop: 14 }}>
        <span>Note (optional for approve, recommended for reject)</span>
        <input type="text" data-testid="gate2-note" value={note} onChange={(e) => setNote(e.target.value)} />
      </label>
      {error && <div className="error">{error}</div>}
      <div className="row">
        <button className="btn-primary" data-testid="approve-gate2" disabled={busy || !winner} onClick={() => decide(true)}>
          Approve &amp; export</button>
        <button className="btn-danger" data-testid="reject-gate2" disabled={busy} onClick={() => decide(false)}>Reject</button>
      </div>
    </div>
  );
}
