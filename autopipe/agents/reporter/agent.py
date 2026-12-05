"""Reporter: writes run_report.md (spec, data profile, candidates, leaderboard, failure cases, cost, repro)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from autopipe.agents.experiment_agent.tools import failure_cases, leaderboard
from autopipe.contracts import ExperimentRecord, TaskSpec
from autopipe.contracts.outputs import DataProfile
from autopipe.media import cut_clip, media_kind


def _fmt(v: Any, nd: int = 3) -> str:
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return "" if v is None else str(v)


def _events(x: dict[str, Any]) -> str:
    evs = x.get("events")
    if evs is not None:
        return ", ".join(f"{e['start_s']:.1f}-{e['end_s']:.1f}s" for e in evs) or "none"
    if "label" in x:
        t = x.get("time_s")
        return f"{x.get('label')}" + (f" @ {t:.1f}s" if isinstance(t, (int, float)) else "")
    if "boxes" in x:
        return f"{len(x['boxes'])} box(es)"
    if "items" in x:
        return "; ".join(i["text"][:40] for i in x["items"]) or "none"
    if "results" in x:
        return f"{len(x['results'])} queries"
    return json.dumps(x)[:80]


class Reporter:
    def write(self, out_dir: Path, run: dict[str, Any], spec: TaskSpec, profile: DataProfile,
              candidates: list[dict[str, Any]], exps: list[ExperimentRecord], winner: ExperimentRecord | None,
              baseline: ExperimentRecord | None, rounds: list[dict[str, Any]], usage: dict[str, Any],
              export_dir: Path | None, notes: list[str]) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        L: list[str] = []
        opts = run.get("options_json") or {}
        L += [f"# Run Report: {spec.title}", "",
              f"Run `{run['id']}` · task `{spec.task_id}` · final state **{run['state']}** · "
              f"eval set `{run.get('eval_version')}`", ""]
        if winner is not None:
            wm = winner.metrics_json
            L += ["## Summary", "",
                  f"- Winner: **{winner.candidate_id}** (`{winner.id}`), {spec.metric.primary} = "
                  f"**{_fmt(wm.get('primary'))}** (bar {spec.metric.min_acceptable}).",
                  f"- Baseline: {baseline.candidate_id if baseline else 'n/a'} = "
                  f"{_fmt(baseline.metrics_json.get('primary')) if baseline else 'n/a'}."]
            if export_dir:
                L.append(f"- Exported to `{export_dir}` (Docker image with `POST /process`, batch CLI, pipeline.yaml).")
            L.append("")
        L += [f"- {n}" for n in notes] + ([""] if notes else [])
        if opts.get("gate_mode") == "auto":
            L += ["> **Gates were auto-approved** (unattended test mode). Gate 1 labels were confirmed by a simulated "
                  "reviewer using the provided reference labels, not by a person.", ""]
        L += ["## Task spec", "", "```yaml", spec.to_yaml().strip(), "```", ""]
        L += ["## Data profile", "",
              f"{profile.n_files} file(s), {profile.total_duration_s:.0f}s of video, modalities {profile.modalities}, "
              f"fps {profile.fps_hist}, resolutions {profile.resolution_hist}, audio in {profile.audio_present}.",
              "Strata: " + ", ".join(f"`{k}` ({len(v)})" for k, v in profile.strata.items()), ""]
        if profile.corrupt:
            L += ["Corrupt files: " + ", ".join(profile.corrupt), ""]
        es = opts.get("eval_summary") or {}
        L += ["## Eval set", "",
              f"{es.get('n_items', '?')} items ({es.get('n_reviewed', '?')} reviewed at Gate 1, agreement "
              f"{_fmt(es.get('agreement'), 2)}), content hash `{(es.get('content_hash') or '')[:16]}`. "
              f"Train pool: {len(opts.get('train_pool', []))} file(s), checked for overlap with the eval set.", ""]
        L += ["## Candidates", "", "| id | family | description |", "|---|---|---|"]
        for c in candidates:
            L.append(f"| {c['id']} | {c['family']} | {c['description']} |")
        L += ["", f"Research mode: {opts.get('research_mode', 'offline')}. Notes: `research_notes.md`.", ""]
        L += ["## Leaderboard", "",
              f"| # | experiment | candidate | status | {spec.metric.primary} | precision | recall | latency s/min | "
              "API $ | compute s | constraints |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate([r for r in leaderboard(exps) if r["status"] != "running"], 1):
            mark = " **(winner)**" if winner and r["experiment_id"] == winner.id else ""
            viol = "; ".join(r["constraint_violations"]) or "ok"
            L.append(f"| {i} | `{r['experiment_id'][-8:]}`{mark} | {r['candidate_id']} | {r['status']} | "
                     f"{_fmt(r['primary'])} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | "
                     f"{_fmt(r['latency_per_minute_s'], 1)} | {r['api_usd']:.3f} | {r['gpu_seconds']:.1f} | {viol} |")
        L += ["", "### Rounds", ""]
        for rd in rounds:
            L.append(f"- Round {rd['round']}: {len(rd.get('experiments', []))} experiment(s), best so far "
                     f"{_fmt(rd.get('best'))}. {rd.get('analysis', '')}")
            for p in rd.get("proposals", []):
                L.append(f"  - {p['candidate_id']}: {p['change']} — _{p['hypothesis']}_")
        L.append("")
        if winner is not None:
            L += ["## Failure cases (winner)", ""]
            cases = failure_cases(winner, 10)
            clips_dir = out_dir / "clips"
            for c in cases:
                clip = ""
                if spec.output.type.value == "temporal_events" and media_kind(c["media"]) == "video":
                    spans = (c["ref"].get("events") or []) + (c["pred"].get("events") or [])
                    if spans:
                        s0 = min(e["start_s"] for e in spans)
                        s1 = max(e["end_s"] for e in spans)
                        try:
                            p = cut_clip(c["media"], clips_dir / f"{c['item_id']}.mp4", s0, s1)
                            clip = f" [clip](clips/{p.name})"
                        except Exception:
                            clip = ""
                L.append(f"- `{c['item_id']}` ({c.get('stratum')}) score {_fmt(c['score'], 2)}: expected "
                         f"{_events(c['ref'])}; got {_events(c['pred'])}.{clip}")
            L.append("")
        L += ["## Cost", "",
              f"- Compute: {usage.get('gpu_seconds', 0):.1f} s metered (budget {spec.budget.gpu_hours} h)",
              f"- API: ${usage.get('api_usd', 0):.3f} (budget ${spec.budget.api_usd})",
              f"- Wall clock (active): {usage.get('wall_clock_s', 0) / 60:.1f} min (budget {spec.budget.wall_clock_hours} h)",
              ""]
        L += ["### By experiment", "", "| experiment | candidate | compute s | API $ |", "|---|---|---|---|"]
        for e in exps:
            L.append(f"| `{e.id[-8:]}` | {e.candidate_id} | {e.gpu_seconds:.1f} | {e.api_usd:.3f} |")
        L += ["", "## How to reproduce", ""]
        if winner is not None:
            L += [f"Code hash `{winner.code_hash}`, data version `{winner.data_version}`, eval `{winner.eval_version}`, "
                  f"seed {winner.seed}.", "", "```bash",
                  f"autopipe eval {export_dir or '<export>'}/pipeline.yaml --task-spec task_spec.yaml "
                  f"--eval {winner.eval_version}",
                  f"docker build -t pipeline {export_dir or '<export>'} && docker run -p 8080:8080 pipeline",
                  "```"]
        L.append("")
        path = out_dir / "run_report.md"
        path.write_text("\n".join(L))
        return path
