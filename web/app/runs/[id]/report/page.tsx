"use client";

import Link from "next/link";
import { useParams } from "next/navigation";
import { useEffect, useMemo, useState } from "react";
import StateBadge from "@/components/StateBadge";
import { api, API_URL, exportUrl, Run } from "@/lib/api";
import { renderMarkdown } from "@/lib/markdown";

export default function ReportPage() {
  const { id } = useParams<{ id: string }>();
  const [run, setRun] = useState<Run | null>(null);
  const [md, setMd] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.run(id).then(setRun).catch((e) => setError((e as Error).message));
    api.report(id).then(setMd).catch((e) => setError((e as Error).message));
  }, [id]);

  // relative links in the report (clips/...) are served by /runs/{id}/report/...
  const html = useMemo(() => (md ? renderMarkdown(md, `${API_URL}/runs/${id}/report`) : ""), [md, id]);

  return (
    <div>
      <div className="panel row">
        <Link href={`/runs/${id}`}>← back to run</Link>
        <span className="spacer" />
        {run && <StateBadge state={run.state} />}
        {run?.has_export ? (
          <a className="btn btn-primary" href={exportUrl(id)} download data-testid="export-button">Export pipeline (.zip)</a>
        ) : (
          <span className="muted small" data-testid="no-export">No export for this run</span>
        )}
      </div>
      {error && <div className="error">{error}</div>}
      <div className="panel">
        {md === null && !error && <p className="muted">Loading report…</p>}
        {/* HTML is produced by renderMarkdown, which escapes raw HTML and filters URLs */}
        <article className="markdown" data-testid="report" dangerouslySetInnerHTML={{ __html: html }} />
      </div>
    </div>
  );
}
