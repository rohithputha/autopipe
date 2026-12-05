"use client";

import { useEffect, useMemo, useState } from "react";
import { absUrl, LabelingTask } from "@/lib/api";

type Labels = Record<string, unknown>;

interface EditorProps {
  task: LabelingTask;
  labels: Labels;
  classes: string[];
  onChange: (labels: Labels) => void;
}

/* ------------------------------------------------------------------ media */

interface Box { label?: string; x1: number; y1: number; x2: number; y2: number; t?: number; confidence?: number }

const COLORS = ["#ff4d4f", "#40a9ff", "#73d13d", "#ffc53d", "#b37feb", "#36cfc9"];

export function MediaPreview({ task, boxes }: { task: LabelingTask; boxes?: Box[] }) {
  const src = absUrl(task.media_url);
  const [size, setSize] = useState<{ w: number; h: number } | null>(null);
  const classes = useMemo(() => Array.from(new Set((boxes ?? []).map((b) => b.label ?? ""))), [boxes]);

  if (task.media_kind === "video") {
    return <div className="media-wrap"><video controls preload="metadata" src={src} data-testid="media-video" /></div>;
  }
  if (task.media_kind === "audio") {
    return <audio controls preload="metadata" src={src} style={{ width: "100%" }} data-testid="media-audio" />;
  }
  if (task.media_kind === "image") {
    // Boxes in [0,1] are treated as normalised coordinates, otherwise as pixels of the natural image size.
    const normalised = (boxes ?? []).length > 0 && (boxes ?? []).every((b) => Math.max(b.x1, b.y1, b.x2, b.y2) <= 1.0001);
    const vb = normalised ? { w: 1, h: 1 } : size;
    return (
      <div className="media-wrap">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt={task.item_id} data-testid="media-image"
          onLoad={(e) => setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })} />
        {vb && boxes && boxes.length > 0 && (
          <svg viewBox={`0 0 ${vb.w} ${vb.h}`} preserveAspectRatio="none" data-testid="box-overlay">
            {boxes.map((b, i) => {
              const c = COLORS[Math.max(0, classes.indexOf(b.label ?? "")) % COLORS.length];
              return (
                <g key={i}>
                  <rect x={Math.min(b.x1, b.x2)} y={Math.min(b.y1, b.y2)} width={Math.abs(b.x2 - b.x1)}
                    height={Math.abs(b.y2 - b.y1)} fill="none" stroke={c} strokeWidth={2}
                    vectorEffect="non-scaling-stroke" />
                </g>
              );
            })}
          </svg>
        )}
      </div>
    );
  }
  return (
    <div className="muted small">
      {task.media_kind === "corpus" ? "Document corpus" : "Media"}:{" "}
      <a href={src} target="_blank" rel="noreferrer">open</a>
    </div>
  );
}

/* ------------------------------------------------------------------ editors */

function JsonEditor({ value, onChange, rows = 8 }: { value: unknown; onChange: (v: Labels) => void; rows?: number }) {
  const pretty = useMemo(() => JSON.stringify(value, null, 2), [value]);
  const [text, setText] = useState(pretty);
  const [err, setErr] = useState<string | null>(null);
  useEffect(() => { setText(pretty); setErr(null); }, [pretty]);
  return (
    <div>
      <textarea className="mono" rows={rows} value={text} data-testid="labels-json"
        onChange={(e) => {
          setText(e.target.value);
          try {
            const v = JSON.parse(e.target.value);
            if (!v || typeof v !== "object" || Array.isArray(v)) throw new Error("must be a JSON object");
            setErr(null);
            onChange(v);
          } catch (ex) {
            setErr((ex as Error).message);
          }
        }} />
      {err && <div className="error small">Invalid JSON: {err}</div>}
    </div>
  );
}

interface Ev { start_s: number; end_s: number; label: string; [k: string]: unknown }

function EventsEditor({ labels, classes, onChange }: Omit<EditorProps, "task">) {
  const events = (Array.isArray(labels.events) ? labels.events : []) as Ev[];
  const set = (evs: Ev[]) => onChange({ ...labels, events: evs });
  const upd = (i: number, patch: Partial<Ev>) => set(events.map((e, j) => (j === i ? { ...e, ...patch } : e)));
  return (
    <div>
      {events.length === 0 && <div className="muted small">No events.</div>}
      <table className="events-edit" data-testid="events-editor">
        <tbody>
          {events.map((ev, i) => (
            <tr key={i}>
              <td><input type="number" step="0.1" value={ev.start_s} aria-label="start seconds"
                onChange={(e) => upd(i, { start_s: Number(e.target.value) })} /></td>
              <td>→</td>
              <td><input type="number" step="0.1" value={ev.end_s} aria-label="end seconds"
                onChange={(e) => upd(i, { end_s: Number(e.target.value) })} /></td>
              <td>
                {classes.length ? (
                  <select value={ev.label} onChange={(e) => upd(i, { label: e.target.value })}>
                    {!classes.includes(ev.label) && <option value={ev.label}>{ev.label}</option>}
                    {classes.map((c) => <option key={c} value={c}>{c}</option>)}
                  </select>
                ) : (
                  <input type="text" value={ev.label} onChange={(e) => upd(i, { label: e.target.value })} />
                )}
              </td>
              <td><button type="button" className="btn-sm btn-danger" aria-label="delete event"
                onClick={() => set(events.filter((_, j) => j !== i))}>×</button></td>
            </tr>
          ))}
        </tbody>
      </table>
      <button type="button" className="btn-sm" onClick={() => {
        const last = events[events.length - 1];
        const start = last ? Number(last.end_s) + 1 : 0;
        set([...events, { start_s: start, end_s: start + 2, label: classes[0] ?? last?.label ?? "event" }]);
      }}>+ add event</button>
    </div>
  );
}

function ClassificationEditor({ labels, classes, onChange }: Omit<EditorProps, "task">) {
  const cur = String(labels.label ?? "");
  const opts = classes.includes(cur) || !cur ? classes : [cur, ...classes];
  return (
    <div className="row">
      {opts.length ? (
        <select value={cur} data-testid="class-select" onChange={(e) => onChange({ ...labels, label: e.target.value })}>
          {opts.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>
      ) : (
        <input type="text" value={cur} onChange={(e) => onChange({ ...labels, label: e.target.value })} />
      )}
      {labels.time_s !== undefined && <span className="muted small">at {String(labels.time_s)} s</span>}
    </div>
  );
}

export function LabelEditor(props: EditorProps) {
  const { task, labels, onChange } = props;
  switch (task.output_type) {
    case "temporal_events":
      return <EventsEditor {...props} />;
    case "classification":
      return <ClassificationEditor {...props} />;
    case "detection": {
      const boxes = (Array.isArray(labels.boxes) ? labels.boxes : []) as Box[];
      return (
        <div>
          <div className="small muted">{boxes.length} box(es) — edit as JSON:</div>
          <JsonEditor value={labels} onChange={onChange} rows={6} />
        </div>
      );
    }
    default:
      return <JsonEditor value={labels} onChange={onChange} />;
  }
}

export function boxesOf(labels: Labels): Box[] | undefined {
  return Array.isArray(labels.boxes) ? (labels.boxes as Box[]).filter(
    (b) => b && [b.x1, b.y1, b.x2, b.y2].every((v) => typeof v === "number")) : undefined;
}
