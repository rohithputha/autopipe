"use client";

import { fmt, LeaderboardRow } from "@/lib/api";

export default function Leaderboard({ rows, winnerId, metric }: {
  rows: LeaderboardRow[] | null; winnerId?: string | null; metric?: string;
}) {
  return (
    <div className="panel" data-testid="leaderboard">
      <h2>Leaderboard {metric && <span className="muted small">(primary: {metric})</span>}</h2>
      {rows?.[0]?.split === "dev" && (
        <p className="muted small" data-testid="leaderboard-dev-note" style={{ marginTop: -6 }}>
          Dev-split scores, the same ones the agents see. Hidden test scores are shown at Gate 2.</p>)}
      {rows?.[0]?.split === "test" && (
        <p className="muted small" style={{ marginTop: -6 }}>Hidden test-split scores (the agents never saw these).</p>)}
      {!rows || rows.length === 0 ? (
        <p className="muted">No experiments yet.</p>
      ) : (
        <div style={{ overflowX: "auto" }}>
          <table>
            <thead>
              <tr>
                <th>#</th><th>Candidate</th><th>Status</th>
                <th className="num">Primary</th><th className="num">Precision</th><th className="num">Recall</th>
                <th className="num">Latency s/min</th><th className="num">API $</th><th className="num">GPU s</th>
                <th>Violations</th><th>Hypothesis</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r, i) => (
                <tr key={r.experiment_id} data-testid="leaderboard-row"
                  className={r.experiment_id === winnerId ? "winner" : ""}>
                  <td>{i + 1}</td>
                  <td><code>{r.candidate_id}</code><div className="muted small">{r.experiment_id}</div></td>
                  <td><span className={`badge ${r.status === "succeeded" ? "ok" : r.status === "failed" ? "bad" : "gray"}`}>
                    {r.status}</span></td>
                  <td className="num"><strong>{fmt(r.primary)}</strong></td>
                  <td className="num">{fmt(r.precision)}</td>
                  <td className="num">{fmt(r.recall)}</td>
                  <td className="num">{fmt(r.latency_per_minute_s, 2)}</td>
                  <td className="num">{fmt(r.api_usd, 2)}</td>
                  <td className="num">{fmt(r.gpu_seconds, 1)}</td>
                  <td className="small">{r.constraint_violations?.length
                    ? <span className="badge bad">{r.constraint_violations.join(", ")}</span> : "—"}</td>
                  <td className="small muted" style={{ maxWidth: 320 }}>
                    {(r.hypothesis ?? r.notes ?? "").replace(/^Hypothesis:\s*/, "")}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  );
}
