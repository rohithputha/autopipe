"""Run state machine (SPEC sections 3 and 4): profiling -> spec -> eval -> GATE 1 -> research ->
experiments -> GATE 2 -> packaging -> report. Persisted in the DB; each `step` advances one phase."""

from __future__ import annotations

import json
import logging
import time
import traceback
from pathlib import Path
from typing import Any

import yaml

from autopipe.agents.catalog import FINETUNED_PLACEHOLDER, substitute
from autopipe.agents.eval_builder.agent import EvalBuilder
from autopipe.agents.eval_builder.schemas import Gate1Submission, ReviewSummary
from autopipe.agents.eval_builder.tools import SimulatedReviewer
from autopipe.agents.experiment_agent.agent import ExperimentAgent, feasible, primary, should_stop
from autopipe.agents.reporter.agent import Reporter
from autopipe.agents.research_agent.agent import ResearchAgent
from autopipe.agents.spec_agent.agent import SpecAgent
from autopipe.contracts import (
    Budget,
    BudgetUsage,
    CandidateList,
    ExperimentRecord,
    ExperimentStatus,
    GateMode,
    PipelineManifest,
    RunCreate,
    RunState,
    TaskSpec,
)
from autopipe.contracts.outputs import DataProfile
from autopipe.evals.versioning import EvalSet, EvalStore
from autopipe.orchestrator.scheduler import BudgetExceeded, BudgetMeter, JobRequest, RunStopped, Scheduler
from autopipe.profiler import profile_dir
from autopipe.registry import ModelRegistry, autopipe_home
from autopipe.runner.backends import get_backend
from autopipe.storage.db import DB

log = logging.getLogger("autopipe.orchestrator")

AGREEMENT_MIN = 0.8
MAX_SPEC_REVISIONS = 1
WAITING = {RunState.awaiting_gate1, RunState.awaiting_gate2}


class GateError(RuntimeError):
    pass


class Orchestrator:
    def __init__(self, db: DB | None = None, registry: ModelRegistry | None = None, platform: Any = None):
        self.db = db or DB()
        self.registry = registry or ModelRegistry.default()
        self.evals = EvalStore(autopipe_home() / "evals")
        self.platform = platform  # AgentPlatform for research_mode=agentic (overrides the provider choice)
        self._platforms: dict[str, Any] = {}

    def agent_platform(self, provider: str = "claude", harness: str = "default") -> Any:
        if self.platform is not None:
            return self.platform
        key = f"{provider}/{harness}"
        if key not in self._platforms:
            from autopipe.research.platform import default_platform

            self._platforms[key] = default_platform(provider, harness)
        return self._platforms[key]

    # ------------------------------------------------------------------ paths & helpers
    def run_dir(self, run_id: str) -> Path:
        d = autopipe_home() / "runs" / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _opts(self, run: dict[str, Any]) -> dict[str, Any]:
        return dict(run.get("options_json") or {})

    def _set_opts(self, run_id: str, **kw: Any) -> dict[str, Any]:
        run = self.db.get_run(run_id)
        opts = {**self._opts(run), **kw}
        self.db.update_run(run_id, options_json=json.loads(json.dumps(opts, default=str)))
        return opts

    def spec(self, run: dict[str, Any]) -> TaskSpec:
        return TaskSpec.model_validate(run["spec_json"])

    def profile(self, run: dict[str, Any]) -> DataProfile:
        return DataProfile.model_validate(run["profile_json"])

    def _labels(self, run: dict[str, Any]) -> dict[str, Any] | None:
        ld = self._opts(run).get("labels_dir")
        if not ld:
            return None
        p = Path(ld)
        f = p / "reference.json" if p.is_dir() else p
        return json.loads(f.read_text()) if f.exists() else None

    def _usage(self, run: dict[str, Any]) -> BudgetUsage:
        return BudgetUsage.model_validate(run.get("usage_json") or {})

    # ------------------------------------------------------------------ public API
    def create_run(self, req: RunCreate) -> str:
        if not Path(req.data_dir).is_dir():
            raise ValueError(f"data_dir {req.data_dir} is not a directory")
        opts = req.model_dump(exclude={"description", "data_dir", "task_spec"})
        opts["data_dir"] = str(Path(req.data_dir).resolve())
        if req.labels_dir:
            opts["labels_dir"] = str(Path(req.labels_dir).resolve())
        if req.research_mode == "agentic":
            try:
                self.agent_platform(req.agent_provider, req.agent_harness)
            except RuntimeError as e:
                raise ValueError(str(e)) from None
        rid = self.db.create_run(description=req.description, data_dir=opts["data_dir"], gate_mode=req.gate_mode.value,
                                 options_json={**opts, "spec_override": req.task_spec})
        return rid

    def stop(self, run_id: str) -> None:
        self.db.update_run(run_id, stop_requested=1)
        run = self.db.get_run(run_id)
        if RunState(run["state"]) in WAITING or RunState(run["state"]) == RunState.created:
            self.db.set_state(run_id, RunState.stopped, "stopped by user")

    def drive(self, run_id: str, max_steps: int = 100) -> RunState:
        """Advance until the run waits at a gate or ends."""
        for _ in range(max_steps):
            state = RunState(self.db.get_run(run_id)["state"])
            if state.terminal or state in WAITING:
                return state
            self.step(run_id)
        return RunState(self.db.get_run(run_id)["state"])

    def step(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        state = RunState(run["state"])
        if state.terminal or state in WAITING:
            return
        if run.get("stop_requested"):
            self.db.set_state(run_id, RunState.stopped, "stopped by user")
            return
        t0 = time.time()
        try:
            handler = {
                RunState.created: self._phase_profile,
                RunState.profiling: self._phase_spec,
                RunState.spec_drafted: self._phase_eval_draft,
                RunState.eval_drafted: self._phase_gate1_enter,
                RunState.eval_frozen: self._phase_research,
                RunState.researching: self._phase_experiments,
                RunState.experimenting: self._phase_experiments,
                RunState.packaging: self._phase_package,
            }[state]
            handler(run_id)
        except BudgetExceeded as e:
            self.db.set_state(run_id, RunState.budget_exceeded, str(e), error=str(e))
            self._safe_report(run_id, notes=[f"Run stopped: {e}"])
        except RunStopped as e:
            self.db.set_state(run_id, RunState.stopped, str(e))
            self._safe_report(run_id, notes=["Run stopped by the user."])
        except Exception as e:
            tb = traceback.format_exc()
            log.error("run %s failed in %s: %s", run_id, state, tb)
            self.db.set_state(run_id, RunState.failed, f"failed in {state.value}: {e}", error=tb[-4000:])
        finally:
            run = self.db.get_run(run_id)
            if state not in (RunState.researching, RunState.experimenting):  # scheduler meters its own wall time
                u = self._usage(run)
                u.wall_clock_s += time.time() - t0
                self.db.update_run(run_id, usage_json=u.model_dump())
            self._check_budget(run_id)

    def _check_budget(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        if not run.get("spec_json") or RunState(run["state"]).terminal:
            return
        meter = BudgetMeter(Budget.model_validate(run["spec_json"]["budget"]), self._usage(run))
        reason = meter.exceeded(meter.usage)
        if reason:
            self.db.set_state(run_id, RunState.budget_exceeded, reason, error=reason)

    # ------------------------------------------------------------------ phases
    def _phase_profile(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        self.db.set_state(run_id, RunState.profiling, "profiling uploaded data")
        prof = profile_dir(run["data_dir"])
        (self.run_dir(run_id) / "data_profile.json").write_text(prof.model_dump_json(indent=2))
        self.db.update_run(run_id, profile_json=prof.model_dump(mode="json"))
        self.db.log(run_id, "profile", f"{prof.n_files} files, {prof.total_duration_s:.0f}s, strata "
                    f"{len(prof.strata)}", {"modalities": prof.modalities})

    def _phase_spec(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        opts = self._opts(run)
        feedback = opts.get("pending_feedback")
        if feedback is not None:
            self._set_opts(run_id, pending_feedback=None)
        override = opts.get("spec_override")
        labels = self._labels(run)
        if labels and "__corpus__" in labels:
            labels = None
        if override and not feedback:
            spec = TaskSpec.model_validate(override)
            draft_q, assumptions, mode = [], ["task spec supplied by the user"], "provided"
        else:
            d = SpecAgent().run(run["description"], self.profile(run), labels, feedback=feedback,
                                overrides=None if not override else {k: override[k] for k in ("budget",) if k in override})
            spec, draft_q, assumptions, mode = d.task_spec, d.questions, d.assumptions, d.mode
        (self.run_dir(run_id) / "task_spec.yaml").write_text(spec.to_yaml())
        self.db.update_run(run_id, spec_json=spec.model_dump(mode="json", by_alias=True), task_id=spec.task_id)
        self._set_opts(run_id, spec_questions=draft_q, spec_assumptions=assumptions, spec_mode=mode)
        self.db.set_state(run_id, RunState.spec_drafted, f"task spec drafted ({mode}): {spec.output.type.value}, "
                          f"{spec.metric.primary}", {"questions": draft_q})

    def _phase_eval_draft(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        spec = self.spec(run)
        es, train, info = EvalBuilder(self.registry).draft(
            spec, self.profile(run), run["data_dir"], self.run_dir(run_id) / "eval_build", self._labels(run))
        self.evals.save_draft(es.model_copy(update={"task_id": self._draft_key(run_id, spec)}))
        u = self._usage(run)
        u.api_usd += info.get("auto_label_api_usd", 0.0)
        self.db.update_run(run_id, usage_json=u.model_dump())
        self._set_opts(run_id, train_pool=train, labeler_pipeline=info["labeler_pipeline"])
        self.db.set_state(run_id, RunState.eval_drafted, f"eval draft: {len(es.items)} items auto-labelled, "
                          f"{sum(i.needs_review for i in es.items)} queued for review")

    def _draft_key(self, run_id: str, spec: TaskSpec | None = None) -> str:
        return f"draft__{run_id}"  # stable across spec revisions

    def load_draft(self, run_id: str) -> EvalSet:
        run = self.db.get_run(run_id)
        return self.evals.load_draft(self._draft_key(run_id, self.spec(run)))

    def _phase_gate1_enter(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        self.db.set_state(run_id, RunState.awaiting_gate1, "GATE 1: confirm the task spec and eval labels")
        if GateMode(run["gate_mode"]) == GateMode.auto:
            refs = self._labels(run) or {}
            decisions = SimulatedReviewer(refs).review(self.load_draft(run_id))
            self.submit_gate1(run_id, Gate1Submission(decisions=decisions), auto=True)

    def submit_gate1(self, run_id: str, sub: Gate1Submission, auto: bool = False) -> ReviewSummary:
        run = self.db.get_run(run_id)
        if RunState(run["state"]) != RunState.awaiting_gate1:
            raise GateError(f"run is in state {run['state']}, not awaiting_gate1")
        spec = self.spec(run)
        if sub.spec_overrides:
            merged = {**spec.model_dump(mode="json", by_alias=True)}
            for k, v in sub.spec_overrides.items():
                merged[k] = {**merged[k], **v} if isinstance(v, dict) and isinstance(merged.get(k), dict) else v
            spec = TaskSpec.model_validate(merged)
            self.db.update_run(run_id, spec_json=spec.model_dump(mode="json", by_alias=True))
            (self.run_dir(run_id) / "task_spec.yaml").write_text(spec.to_yaml())
        draft = self.load_draft(run_id)
        summary = EvalBuilder.apply_review(draft, sub.decisions)
        self.evals.save_draft(draft)
        opts = self._opts(run)
        revisions = int(opts.get("spec_revisions", 0))
        self.db.log(run_id, "gate1", f"review: {summary.accepted} accepted, {summary.fixed} fixed, "
                    f"{summary.rejected} rejected; agreement {summary.agreement:.2f}", summary.model_dump())
        if summary.agreement < AGREEMENT_MIN and not sub.force and revisions < MAX_SPEC_REVISIONS:
            # spec is probably ambiguous: back to the Spec Agent with the disagreements, then re-label
            # the worker re-drafts the spec with this feedback (state profiling -> _phase_spec)
            self._set_opts(run_id, spec_revisions=revisions + 1, pending_feedback=summary.disagreements)
            self.db.set_state(run_id, RunState.profiling, f"agreement {summary.agreement:.0%} < 80%: revising spec")
            return summary
        notes = []
        if summary.agreement < AGREEMENT_MIN:
            notes.append(f"agreement {summary.agreement:.0%} stayed below 80% after {revisions} spec revision(s); "
                         "frozen with the reviewer's corrections" + (" (forced)" if sub.force else ""))
        frozen = self.evals.freeze(draft.model_copy(update={"task_id": spec.task_id}))
        eval_version = f"{spec.task_id}/eval_v{frozen.version}"
        self._set_opts(run_id, eval_ref={"task_id": spec.task_id, "version": frozen.version},
                       eval_summary={"n_items": len(frozen.items), "n_reviewed": summary.reviewed + summary.rejected,
                                     "agreement": summary.agreement, "content_hash": frozen.content_hash},
                       gate1={"auto": auto, **summary.model_dump(exclude={"disagreements"})}, eval_notes=notes)
        self.db.set_state(run_id, RunState.eval_frozen, f"eval frozen as {eval_version}", eval_version=eval_version)
        return summary

    def _phase_research(self, run_id: str) -> None:
        run = self.db.get_run(run_id)
        self.db.set_state(run_id, RunState.researching, "researching approaches")
        if self._opts(run).get("research_mode") == "agentic":
            self._agentic_research(run_id)
            return
        out = ResearchAgent().run(self.spec(run), self.profile(run), self.registry)
        rd = self.run_dir(run_id)
        (rd / "research_notes.md").write_text(out.notes_md)
        (rd / "candidates.yaml").write_text(CandidateList(candidates=out.candidates).to_yaml())
        self._set_opts(run_id, candidates=[c.model_dump(mode="json") for c in out.candidates], research_mode=out.mode,
                       round=0, rounds=[])
        self.db.log(run_id, "research", f"{len(out.candidates)} candidates ({out.mode})",
                    {"candidates": [c.id for c in out.candidates]})

    def _phase_experiments(self, run_id: str) -> None:
        """One round per call: plan -> run (budgeted) -> record -> stop check."""
        run = self.db.get_run(run_id)
        if RunState(run["state"]) == RunState.researching:
            self.db.set_state(run_id, RunState.experimenting, "experiments started")
            run = self.db.get_run(run_id)
        if self._opts(run).get("research_mode") == "agentic":
            self._agentic_engineering(run_id)
            return
        spec = self.spec(run)
        opts = self._opts(run)
        round_no = int(opts.get("round", 0))
        cands = CandidateList(candidates=opts["candidates"]).candidates
        exps = self.db.list_experiments(run_id)
        plan = ExperimentAgent().plan(round_no, spec, cands, exps, self.registry, k=int(opts.get("k", 3)))
        rounds = list(opts.get("rounds", []))
        max_rounds = int(opts.get("max_rounds", 2))
        if plan.analysis:
            self.db.log(run_id, "analysis", plan.analysis.summary, plan.analysis.model_dump())
        if plan.stop or not plan.proposals:
            self._finish_experiments(run_id, plan.stop_reason or "no proposals")
            return
        sched = self._scheduler(run_id, run, spec)
        ref = opts["eval_ref"]
        base_cfg = {"task_spec": spec.model_dump(mode="json", by_alias=True), "eval_root": str(self.evals.root),
                    "eval_version": ref["version"]}
        mounts = [run["data_dir"]]
        exp_reqs, ft_reqs = [], []
        for p in plan.proposals:
            if p.kind == "finetune":
                tr = p.training or {}
                ft_reqs.append((p, JobRequest(
                    candidate_id=p.candidate_id, kind="finetune", hypothesis=p.hypothesis, gpus=1, expected_cost=5,
                    read_only_mounts=mounts,
                    config={"task_id": spec.task_id, "eval_root": str(self.evals.root), "eval_version": ref["version"],
                            "train_media": opts.get("train_pool", []), "teacher": tr["teacher"],
                            "classes": tr["classes"], "model_name": tr["model_name"], "fps": tr.get("fps", 5.0),
                            "min_auto_labels": tr.get("min_auto_labels", 0),
                            "deploy_target": spec.constraints.deploy_target.value})))
            else:
                exp_reqs.append(JobRequest(candidate_id=p.candidate_id, kind="experiment", hypothesis=p.hypothesis,
                                           parent_id=p.parent_experiment_id, config={**base_cfg, "manifest": p.manifest},
                                           expected_cost=_cost_rank(p.manifest), read_only_mounts=mounts))
        done: list[ExperimentRecord] = []
        try:
            if ft_reqs and not opts.get("train_pool"):
                for p, _ in ft_reqs:
                    self.db.log(run_id, "skip", f"{p.candidate_id}: no training data outside the eval set")
                ft_reqs = []
            if ft_reqs:
                ft_done = sched.run_batch([r for _, r in ft_reqs])
                done += ft_done
                for (p, _), rec in zip(ft_reqs, ft_done, strict=False):
                    uri = (rec.metrics_json or {}).get("model_uri")
                    if rec.status == ExperimentStatus.succeeded and uri:
                        self.registry = ModelRegistry.default()  # pick up the new model
                        exp_reqs.append(JobRequest(
                            candidate_id=p.candidate_id, kind="experiment", parent_id=rec.id,
                            hypothesis=f"{p.hypothesis} (student {uri})", read_only_mounts=mounts,
                            config={**base_cfg, "manifest": substitute(p.manifest, FINETUNED_PLACEHOLDER, uri)}))
            done += sched.run_batch(exp_reqs)
        finally:
            self.db.update_run(run_id, usage_json=sched.meter.usage.model_dump())
        exps = self.db.list_experiments(run_id)
        evals = [e for e in exps if e.status == ExperimentStatus.succeeded and "model_uri" not in e.metrics_json]
        best_feasible = max((primary(e) for e in evals if feasible(e)), default=None)
        best_any = max((primary(e) for e in evals), default=None)
        rounds.append({
            "round": round_no, "best": best_feasible if best_feasible is not None else best_any,
            "best_feasible": best_feasible, "experiments": [e.id for e in done],
            "analysis": plan.analysis.summary if plan.analysis else ("baseline" if round_no == 0 else "candidate sweep"),
            "proposals": [{"candidate_id": p.candidate_id, "change": p.change, "hypothesis": p.hypothesis}
                          for p in plan.proposals],
            "mode": plan.mode,
        })
        self._set_opts(run_id, round=round_no + 1, rounds=rounds)
        self.db.log(run_id, "round", f"round {round_no} done; best feasible {best_feasible}", rounds[-1])
        stop, why = should_stop(spec, [r["best"] for r in rounds if r["best"] is not None and r["round"] >= 1])
        if stop:
            self._finish_experiments(run_id, why)
        elif round_no >= max_rounds + 1:  # round 0 = baseline, 1 = candidates, then max_rounds improvement rounds
            self._finish_experiments(run_id, f"reached {max_rounds} improvement round(s)")

    # ------------------------------------------------------------------ agentic research (decision 0015)
    def _agentic(self, run_id: str) -> tuple[Any, EvalSet, EvalSet]:
        from autopipe.research.agentic import AgenticResearch
        from autopipe.research.contract import split_eval_set

        run = self.db.get_run(run_id)
        spec, opts = self.spec(run), self._opts(run)
        ref = opts["eval_ref"]
        dev, test = split_eval_set(self.evals.load(ref["task_id"], ref["version"]))
        sup = AgenticResearch(
            self.db, run_id, self.agent_platform(opts.get("agent_provider", "claude"),
                                                      opts.get("agent_harness", "default")), spec, self.run_dir(run_id), BudgetMeter(spec.budget, self._usage(run)),
            get_backend(opts.get("backend", "local")), auto=GateMode(run["gate_mode"]) == GateMode.auto, opts=opts,
            stop_check=lambda: bool(self.db.get_run(run_id).get("stop_requested")), data_version=_data_version(run),
            eval_version=run["eval_version"])
        return sup, dev, test

    def _agentic_research(self, run_id: str) -> None:
        sup, dev, test = self._agentic(run_id)
        run = self.db.get_run(run_id)
        wall_before = self._usage(run).wall_clock_s  # step() meters this phase's wall time itself
        try:
            cands, notes = sup.research(self.profile(run), dev, self._opts(run).get("train_pool", []))
        finally:
            u = self._usage(self.db.get_run(run_id))
            u.wall_clock_s = wall_before
            self.db.update_run(run_id, usage_json=u.model_dump())
        rd = self.run_dir(run_id)
        (rd / "research_notes.md").write_text(notes)
        (rd / "candidates.yaml").write_text(CandidateList(candidates=cands).to_yaml())
        split = {"dev_items": len(dev.items), "test_items": len(test.items),
                 "overlap": bool({i.item_id for i in dev.items} & {i.item_id for i in test.items})}
        self._set_opts(run_id, candidates=[c.model_dump(mode="json") for c in cands], research_mode="agentic",
                       round=0, rounds=[], split=split)
        if split["overlap"]:
            self._set_opts(run_id, eval_notes=[*self._opts(self.db.get_run(run_id)).get("eval_notes", []),
                                               "The eval set is too small for a separate hidden test split: agents "
                                               "saw the labels of the items the winner was chosen on."])
        self.db.log(run_id, "research", f"{len(cands)} candidates (agentic)", {"candidates": [c.id for c in cands],
                                                                             **split})

    def _agentic_engineering(self, run_id: str) -> None:
        sup, dev, test = self._agentic(run_id)
        run = self.db.get_run(run_id)
        opts = self._opts(run)
        cands = CandidateList(candidates=opts["candidates"]).candidates
        self.db.log(run_id, "round", f"{len(cands)} engineer agents working")
        reason = sup.engineer(cands, dev, test, opts.get("train_pool", []))
        exps = self.db.list_experiments(run_id)
        ok = [e for e in exps if e.status == ExperimentStatus.succeeded]
        self._set_opts(run_id, rounds=[{"round": 1, "mode": "agentic", "experiments": [e.id for e in exps],
                                        "best": max((primary(e) for e in ok), default=None),
                                        "best_feasible": max((primary(e) for e in ok if feasible(e)), default=None),
                                        "analysis": reason, "proposals": []}])
        if reason == "stopped by user":
            raise RunStopped(reason)
        if "budget exceeded" in reason:
            raise BudgetExceeded(reason)
        self._finish_experiments(run_id, reason)

    def _scheduler(self, run_id: str, run: dict[str, Any], spec: TaskSpec) -> Scheduler:
        opts = self._opts(run)
        meter = BudgetMeter(spec.budget, self._usage(run))
        return Scheduler(self.db, run_id, get_backend(opts.get("backend", "local")), meter,
                         self.run_dir(run_id) / "jobs", data_version=_data_version(run), eval_version=run["eval_version"],
                         parallelism=int(opts.get("parallelism", 2)),
                         stop_check=lambda: bool(self.db.get_run(run_id).get("stop_requested")))

    # ------------------------------------------------------------------ winner & gate 2
    def pick_winner(self, run_id: str) -> tuple[ExperimentRecord | None, ExperimentRecord | None, list[str]]:
        run = self.db.get_run(run_id)
        spec = self.spec(run)
        exps = [e for e in self.db.list_experiments(run_id)
                if e.status == ExperimentStatus.succeeded and "model_uri" not in e.metrics_json]
        cands = {c["id"]: c for c in self._opts(run).get("candidates", [])}
        baseline = next((e for e in sorted(exps, key=lambda e: e.started_at or 0)
                         if cands.get(e.candidate_id, {}).get("family") == "baseline"), None)
        notes = []
        pool = [e for e in exps if feasible(e)]
        if not pool:
            pool = exps
            if exps:
                notes.append("No experiment satisfied the spec's constraints; the best one is shown anyway.")
        winner = max(pool, key=lambda e: (primary(e), -e.api_usd, -e.gpu_seconds), default=None)
        if winner and primary(winner) < spec.metric.min_acceptable:
            notes.append(f"The winner ({primary(winner):.3f}) is below the agreed bar {spec.metric.min_acceptable}.")
        return winner, baseline, notes

    def _finish_experiments(self, run_id: str, reason: str) -> None:
        winner, baseline, notes = self.pick_winner(run_id)
        self._set_opts(run_id, stop_reason=reason, winner_notes=notes)
        self.db.update_run(run_id, winner_experiment_id=winner.id if winner else None)
        self.db.set_state(run_id, RunState.awaiting_gate2, f"experiments done ({reason}); GATE 2: review the winner",
                          {"winner": winner.id if winner else None})
        run = self.db.get_run(run_id)
        if GateMode(run["gate_mode"]) == GateMode.auto:
            self.submit_gate2(run_id, approve=True, auto=True)

    def gate2_payload(self, run_id: str) -> dict[str, Any]:
        from autopipe.agents.experiment_agent.tools import failure_cases

        winner, baseline, notes = self.pick_winner(run_id)
        return {"winner": winner.model_dump(mode="json") if winner else None,
                "baseline": baseline.model_dump(mode="json") if baseline else None,
                "beats_baseline": bool(winner and baseline and primary(winner) > primary(baseline)),
                "failure_cases": failure_cases(winner, 10) if winner else [], "notes": notes}

    def submit_gate2(self, run_id: str, approve: bool, experiment_id: str | None = None, note: str = "",
                     auto: bool = False) -> None:
        run = self.db.get_run(run_id)
        if RunState(run["state"]) != RunState.awaiting_gate2:
            raise GateError(f"run is in state {run['state']}, not awaiting_gate2")
        if not approve:
            self._set_opts(run_id, gate2={"approved": False, "note": note, "auto": auto})
            self.db.set_state(run_id, RunState.stopped, f"GATE 2 rejected: {note}")
            self._safe_report(run_id, notes=[f"Gate 2 rejected by the user: {note}"])
            return
        winner, baseline, _ = self.pick_winner(run_id)
        if experiment_id:
            winner = self.db.get_experiment(experiment_id)
            if winner.run_id != run_id or winner.status != ExperimentStatus.succeeded:
                raise GateError("chosen experiment is not a successful experiment of this run")
        if winner is None:
            raise GateError("no successful experiment to approve")
        beats = baseline is None or primary(winner) > primary(baseline)
        override = bool(experiment_id) and not auto  # a human explicitly chose this experiment (decision 0010)
        self._set_opts(run_id, gate2={"approved": True, "experiment_id": winner.id, "note": note, "auto": auto,
                                      "beats_baseline": beats, "override": override and not beats})
        self.db.update_run(run_id, winner_experiment_id=winner.id)
        if not beats and not override:
            self.db.set_state(run_id, RunState.completed, "no pipeline beat the baseline; nothing exported")
            self._safe_report(run_id, notes=["No candidate beat the baseline on the frozen eval set, so nothing was "
                                             "exported (core promise)."])
            return
        self.db.set_state(run_id, RunState.packaging, f"GATE 2 approved {winner.candidate_id}")

    # ------------------------------------------------------------------ packaging & report
    def _phase_package(self, run_id: str) -> None:
        from autopipe.packager import build_image, export_pipeline, image_tag

        run = self.db.get_run(run_id)
        spec = self.spec(run)
        opts = self._opts(run)
        winner = self.db.get_experiment(run["winner_experiment_id"])
        if winner.config_json.get("kind") == "code":
            from autopipe.packager.code_export import export_code_candidate

            export = export_code_candidate(winner, spec, self.run_dir(run_id) / "export")
            self._set_opts(run_id, export_dir=str(export))
            self.db.log(run_id, "export", f"exported {winner.candidate_id} code to {export}")
            if opts.get("build_image"):
                tag = build_image(export, image_tag(winner.candidate_id.removeprefix("cand_")))
                self._set_opts(run_id, image=tag)
                self.db.log(run_id, "export", f"built docker image {tag}")
            self.db.set_state(run_id, RunState.completed, "run completed")
            self.write_report(run_id)
            return
        manifest = PipelineManifest.model_validate(winner.config_json["manifest"])
        ref = opts["eval_ref"]
        es = self.evals.load(ref["task_id"], ref["version"])
        sample = es.active_items()[0].media if es.active_items() else None
        self.registry = ModelRegistry.default()
        export = export_pipeline(manifest, spec, winner, self.registry, self.run_dir(run_id) / "export", sample,
                                 build_wheel=bool(opts.get("build_wheel", True)))
        self._set_opts(run_id, export_dir=str(export))
        self.db.log(run_id, "export", f"exported {manifest.pipeline_id} to {export}")
        if opts.get("build_image"):
            tag = build_image(export, image_tag(manifest.pipeline_id))
            self._set_opts(run_id, image=tag)
            self.db.log(run_id, "export", f"built docker image {tag}")
        self.write_report(run_id)
        self.db.set_state(run_id, RunState.completed, "run completed")
        self.write_report(run_id)

    def _safe_report(self, run_id: str, notes: list[str]) -> None:
        try:
            self.write_report(run_id, extra_notes=notes)
        except Exception:
            log.exception("report failed for %s", run_id)

    def write_report(self, run_id: str, extra_notes: list[str] | None = None) -> Path | None:
        run = self.db.get_run(run_id)
        if not run.get("spec_json") or not run.get("profile_json"):
            return None
        opts = self._opts(run)
        winner, baseline, notes = self.pick_winner(run_id) if run.get("eval_version") else (None, None, [])
        if run.get("winner_experiment_id"):
            winner = self.db.get_experiment(run["winner_experiment_id"])
        notes = notes + list(opts.get("eval_notes", [])) + list(extra_notes or [])
        if (opts.get("gate2") or {}).get("override"):
            notes.append("Exported by an explicit human choice at Gate 2 although it did not beat the baseline.")
        if opts.get("stop_reason"):
            notes.append(f"Experiments stopped: {opts['stop_reason']}.")
        return Reporter().write(self.run_dir(run_id), run, self.spec(run), self.profile(run),
                                opts.get("candidates", []), self.db.list_experiments(run_id), winner, baseline,
                                opts.get("rounds", []), run.get("usage_json") or {},
                                Path(opts["export_dir"]) if opts.get("export_dir") else None, notes)


def _cost_rank(manifest: dict[str, Any]) -> float:
    return sum(1.0 for b in manifest.get("blocks", []) if b["type"] in ("detector", "vlm_classifier"))


def _data_version(run: dict[str, Any]) -> str:
    from autopipe.evals.versioning import media_content_hash

    try:
        return "data_" + media_content_hash(run["data_dir"])[:12]
    except Exception:
        return "data_unknown"


def load_candidates(path: str | Path) -> CandidateList:
    return CandidateList.model_validate({"candidates": yaml.safe_load(Path(path).read_text())})
