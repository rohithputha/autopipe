"use client";

import { useEffect, useState } from "react";
import { api, asText, Gate1Decision, Gate1Summary, Labeling, LabelingTask } from "@/lib/api";
import { boxesOf, LabelEditor, MediaPreview } from "./LabelEditors";

type Action = Gate1Decision["action"];
interface Draft { action?: Action; labels: Record<string, unknown> }

function Card({ task, draft, classes, onDraft }: {
  task: LabelingTask; draft: Draft; classes: string[]; onDraft: (d: Draft) => void;
}) {
  const [editing, setEditing] = useState(false);
  const act = (a: Action) => onDraft({ ...draft, action: a });
  return (
    <div className={`card ${draft.action ?? ""}`} data-testid="label-card" data-item-id={task.item_id}
      data-action={draft.action ?? "pending"}>
      <div className="row">
        <strong>{task.item_id}</strong>
        <span className="spacer" />
        <span className="badge gray small" title="stratum">{task.stratum}</span>
      </div>
      <MediaPreview task={task} boxes={boxesOf(draft.labels)} />
      {task.output_type === "temporal_events" || task.output_type === "classification" || editing ? (
        <LabelEditor task={task} labels={draft.labels} classes={classes}
          onChange={(labels) => onDraft({ action: "fix", labels })} />
      ) : (
        <div className="row small">
          <span className="muted">{summarize(task.output_type, draft.labels)}</span>
          <span className="spacer" />
          <button type="button" className="btn-sm" onClick={() => setEditing(true)}>Edit labels</button>
        </div>
      )}
      <div className="row">
        <button type="button" className={`btn-sm btn-accept ${draft.action === "accept" ? "active" : ""}`}
          data-testid="accept" onClick={() => act("accept")}>Accept</button>
        <button type="button" className={`btn-sm btn-fix ${draft.action === "fix" ? "active" : ""}`}
          data-testid="fix" onClick={() => { setEditing(true); act("fix"); }}>Fix</button>
        <button type="button" className={`btn-sm btn-reject ${draft.action === "reject" ? "active" : ""}`}
          data-testid="reject" onClick={() => act("reject")}>Reject</button>
      </div>
    </div>
  );
}

function summarize(type: string, labels: Record<string, unknown>): string {
  const n = (k: string) => (Array.isArray(labels[k]) ? (labels[k] as unknown[]).length : 0);
  if (type === "detection") return `${n("boxes")} box(es)`;
  if (type === "extraction") return `${n("items")} item(s)`;
  if (type === "retrieval") return `${n("queries")} quer${n("queries") === 1 ? "y" : "ies"}`;
  return JSON.stringify(labels).slice(0, 80);
}

export default function Gate1({ runId, onSubmitted }: { runId: string; onSubmitted: (s: Gate1Summary) => void }) {
  const [data, setData] = useState<Labeling | null>(null);
  const [drafts, setDrafts] = useState<Record<string, Draft>>({});
  const [force, setForce] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.labeling(runId).then((d) => {
      setData(d);
      setDrafts(Object.fromEntries(d.tasks.map((t) => [t.item_id, { labels: structuredClone(t.auto_labels) }])));
    }).catch((e) => setError((e as Error).message));
  }, [runId]);

  if (error && !data) return <div className="error">{error}</div>;
  if (!data) return <p className="muted">Loading labeling tasks…</p>;

  const classes = (data.spec?.output?.labels ?? []) as string[];
  const decided = Object.values(drafts).filter((d) => d.action).length;
  const total = data.tasks.length;

  async function submit() {
    setBusy(true);
    setError(null);
    try {
      const decisions: Gate1Decision[] = data!.tasks.flatMap((t) => {
        const d = drafts[t.item_id];
        if (!d?.action) return [];
        return [d.action === "fix" ? { item_id: t.item_id, action: "fix", labels: d.labels } : { item_id: t.item_id, action: d.action }];
      });
      const res = await api.gate1(runId, decisions, force);
      onSubmitted(res.summary);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="panel" data-testid="gate1">
      <h2>Gate 1 — confirm the eval labels</h2>
      <p className="muted">
        These labels were generated automatically. Accept the ones that are right, fix the ones that are wrong, and
        reject items that should not be in the eval set. The eval set is frozen when agreement is at least 80 %;
        otherwise the spec is revised and the items are re-labelled.
      </p>
      {(data.questions ?? []).length > 0 && (
        <div className="notice">
          <strong>Questions from the spec agent</strong>
          <ul>{data.questions!.map((q, i) => <li key={i}>{asText(q)}</li>)}</ul>
        </div>
      )}
      <div className="row" style={{ margin: "10px 0" }}>
        <span data-testid="gate1-progress">{decided} / {total} reviewed</span>
        <span className="spacer" />
        <button type="button" data-testid="accept-all" onClick={() => setDrafts((ds) => Object.fromEntries(
          Object.entries(ds).map(([k, d]) => [k, d.action ? d : { ...d, action: "accept" as Action }])))}>
          Accept all remaining
        </button>
        <label className="row small"><input type="checkbox" checked={force} onChange={(e) => setForce(e.target.checked)} />
          force freeze even if agreement &lt; 80 %</label>
        <button type="button" className="btn-primary" data-testid="submit-gate1" disabled={busy || decided === 0}
          onClick={submit}>{busy ? "Submitting…" : `Submit ${decided} decision(s)`}</button>
      </div>
      {decided < total && decided > 0 && (
        <div className="muted small">Items without a decision stay unreviewed.</div>
      )}
      {error && <div className="error">{error}</div>}
      <div className="cards">
        {data.tasks.map((t) => (
          <Card key={t.item_id} task={t} classes={classes} draft={drafts[t.item_id]}
            onDraft={(d) => setDrafts((ds) => ({ ...ds, [t.item_id]: d }))} />
        ))}
      </div>
    </div>
  );
}
