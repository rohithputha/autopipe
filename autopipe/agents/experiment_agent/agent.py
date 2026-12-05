"""Experiment Agent: baseline first, then candidates, then failure-driven single-change experiments."""

from __future__ import annotations

import copy
import json
import re
from collections import Counter
from collections.abc import Callable
from typing import Any

from autopipe.agents.base import agent_client, llm_enabled, load_prompt, log
from autopipe.agents.catalog import (
    FINETUNED_PLACEHOLDER,
    TIER_RANK,
    detector_supports,
    latency_per_minute,
    validate_manifest,
)
from autopipe.agents.experiment_agent.schemas import ExperimentPlan, FailureAnalysis, Proposal
from autopipe.agents.experiment_agent.tools import failure_cases, make_tools
from autopipe.contracts import Candidate, ExperimentRecord, ExperimentStatus, PipelineManifest, TaskSpec
from autopipe.evals.metrics.temporal import match_events, temporal_iou
from autopipe.registry import ModelRegistry

MIN_FAILURE_CASES = 10


def manifest_key(m: dict[str, Any]) -> str:
    return PipelineManifest.model_validate(m).content_hash()


def feasible(e: ExperimentRecord) -> bool:
    return e.status == ExperimentStatus.succeeded and not (e.metrics_json or {}).get("constraint_violations")


def primary(e: ExperimentRecord) -> float:
    v = (e.metrics_json or {}).get("primary")
    return float(v) if isinstance(v, (int, float)) else -1.0


# ----------------------------------------------------------------------------- diagnosis
def diagnose(spec: TaskSpec, exp: ExperimentRecord, cases: list[dict[str, Any]]) -> FailureAnalysis:
    cats: Counter[str] = Counter()
    examples = []
    ot = spec.output.type.value
    for c in cases:
        pred, ref = c.get("pred", {}), c.get("ref", {})
        local: Counter[str] = Counter()
        if "error" in pred:
            local["perception"] += 1
        elif ot == "temporal_events":
            p, g = pred.get("events", []), ref.get("events", [])
            _, up, ug = match_events(p, g, 0.5)
            for j in ug:
                ov = [x for x in p if temporal_iou(x, g[j]) > 0]
                local["temporal" if ov else "perception"] += 1
            for i in up:
                if not any(temporal_iou(p[i], y) > 0 for y in g):
                    local["semantic"] += 1
        elif ot == "classification":
            if pred.get("label") != ref.get("label"):
                local["perception"] += 1
            elif pred.get("time_s") is not None and ref.get("time_s") is not None and \
                    abs(pred["time_s"] - ref["time_s"]) > 0.5:
                local["temporal"] += 1
        elif ot == "detection":
            n_ref, n_pred = len(ref.get("boxes", [])), len(pred.get("boxes", []))
            local["perception" if n_pred < n_ref else "semantic"] += 1 if c.get("score", 1) < 1 else 0
        else:
            local["semantic"] += 1 if c.get("score", 1) < 1 else 0
        cats.update(local)
        if local:
            examples.append({"item_id": c.get("item_id"), "score": round(c.get("score", 0), 3),
                             "errors": dict(local)})
    viol = (exp.metrics_json or {}).get("constraint_violations") or []
    if any("latency" in v or "cost" in v for v in viol):
        cats["cost"] += max(1, sum(cats.values()) // 2)
    dominant = cats.most_common(1)[0][0] if cats else "none"
    summary = (f"Reviewed {len(cases)} lowest-scoring items of {exp.candidate_id}: "
               + ", ".join(f"{k}={v}" for k, v in cats.most_common()) + (f"; violations: {viol}" if viol else ""))
    return FailureAnalysis(experiment_id=exp.id, n_cases_reviewed=len(cases), categories=dict(cats),
                           dominant=dominant, summary=summary, examples=examples[:10])


# ----------------------------------------------------------------------------- single-change tweaks
Tweak = Callable[[dict[str, Any], TaskSpec, ModelRegistry], tuple[dict[str, Any], str, str] | None]


def _block(m: dict[str, Any], btype: str) -> dict[str, Any] | None:
    return next((b for b in m["blocks"] if b["type"] == btype), None)


def _limit_ok(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> bool:
    lim = spec.constraints.max_latency_per_minute_video_s
    return lim is None or latency_per_minute(m, reg, spec.constraints.deploy_target.value) <= lim


def t_merge_gap_up(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
    b = _block(m, "temporal_merger")
    if not b or float(b["params"].get("gap_s", 1.0)) >= 3.0:
        return None
    old = float(b["params"].get("gap_s", 1.0))
    b["params"]["gap_s"] = round(min(3.0, old + 0.6), 2)
    return m, f"temporal_merger.gap_s {old} -> {b['params']['gap_s']}", \
        "fragmented events: bridging short gaps should merge split detections of one event"


def t_tracker_age_up(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
    b = _block(m, "tracker")
    if not b or float(b["params"].get("max_age_s", 1.5)) >= 4.0:
        return None
    old = float(b["params"].get("max_age_s", 1.5))
    b["params"]["max_age_s"] = min(4.0, old * 2)
    return m, f"tracker.max_age_s {old} -> {b['params']['max_age_s']}", \
        "objects drop out during occlusions; keeping tracks alive longer should fill the gaps"


def t_add_smoother(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
    if _block(m, "smoother"):
        return None
    for b in m["blocks"]:
        hits_in = [i for i in b.get("inputs", []) if i.endswith(".hits")]
        if b["type"] in ("temporal_merger", "event_localizer") and hits_in:
            m["blocks"].insert(m["blocks"].index(b), {"id": "smooth", "type": "smoother",
                                                       "params": {"method": "median", "window": 3},
                                                       "inputs": hits_in})
            b["inputs"] = ["smooth.hits" if i == hits_in[0] else i for i in b["inputs"]]
            return m, "insert median smoother (window 3) before " + b["type"], \
                "single-frame flicker splits or invents events; median smoothing should remove it"
    return None


def t_fps(factor: float) -> Tweak:
    def tw(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
        b = _block(m, "frame_sampler")
        if not b:
            return None
        old = float(b["params"].get("fps", 2.0))
        new = round(min(10.0, max(0.5, old * factor)), 2)
        if new == old:
            return None
        b["params"]["fps"] = new
        if factor > 1 and not _limit_ok(m, spec, reg):
            return None
        why = ("denser sampling should catch short / fast events" if factor > 1
               else "fewer frames should bring latency and cost under the constraint")
        return m, f"frame_sampler.fps {old} -> {new}", why
    return tw


def t_conf(delta: float) -> Tweak:
    def tw(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
        b = _block(m, "detector")
        if not b:
            return None
        old = float(b["params"].get("conf", 0.3))
        new = round(min(0.9, max(0.05, old + delta)), 2)
        if new == old:
            return None
        b["params"]["conf"] = new
        why = "lower threshold should recover missed objects" if delta < 0 else "higher threshold should cut false positives"
        return m, f"detector.conf {old} -> {new}", why
    return tw


def t_min_len_up(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
    b = _block(m, "temporal_merger")
    if not b or float(b["params"].get("min_len_s", 0.5)) >= 2.0:
        return None
    old = float(b["params"].get("min_len_s", 0.5))
    b["params"]["min_len_s"] = round(old + 0.5, 2)
    return m, f"temporal_merger.min_len_s {old} -> {b['params']['min_len_s']}", \
        "short spurious events are false positives; a longer minimum should drop them"


def t_swap_detector(direction: str) -> Tweak:
    def tw(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
        b = _block(m, "detector")
        if not b or "$" in str(b["params"].get("model")):
            return None
        cur = reg.resolve(b["params"]["model"])
        classes = b["params"].get("classes", [])
        pool = [e for e in reg.list("detector", available_only=True) if e.uri != cur.uri
                and (e.backend == "blob_head" and set(classes) <= set(e.classes) and spec.task_id[4:24] in e.name
                     or e.backend != "blob_head" and detector_supports(e, classes))]
        if direction == "stronger":
            pool = [e for e in pool if TIER_RANK[e.tier] > TIER_RANK[cur.tier] or e.backend == "blob_head"]
        else:
            tgt = spec.constraints.deploy_target.value
            pool = [e for e in pool if e.latency_on(tgt) < cur.latency_on(tgt)]
        for e in sorted(pool, key=lambda e: (e.backend != "blob_head", -TIER_RANK[e.tier])):
            mm = copy.deepcopy(m)
            _block(mm, "detector")["params"]["model"] = e.uri  # type: ignore[index]
            if _limit_ok(mm, spec, reg):
                return mm, f"detector {cur.uri} -> {e.uri}", (
                    f"perception errors dominate; {e.uri} ({e.tier}) should detect more reliably within the latency "
                    "budget" if direction == "stronger" else f"{e.uri} is cheaper per frame and should meet the "
                    "latency/cost constraints")
        return None
    return tw


def t_rule_threshold(scale: float) -> Tweak:
    def tw(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
        b = _block(m, "rule_engine")
        if not b or not b["params"].get("exprs"):
            return None
        k, expr = next(iter(b["params"]["exprs"].items()))
        nums = re.findall(r"\d+\.\d+", expr)
        if not nums:
            return None
        new = expr.replace(nums[-1], f"{float(nums[-1]) * scale:.3f}", 1)
        b["params"]["exprs"][k] = new
        return m, f"rule {k}: '{expr}' -> '{new}'", "misclassified episodes sit near the rule threshold; moving it " \
            + ("down should catch smaller lifts" if scale < 1 else "up should ignore jitter")
    return tw


def t_window(scale: float) -> Tweak:
    def tw(m: dict[str, Any], spec: TaskSpec, reg: ModelRegistry) -> tuple[dict[str, Any], str, str] | None:
        b = _block(m, "clip_windower")
        if not b:
            return None
        old = float(b["params"].get("window_s", 2.0))
        b["params"]["window_s"] = b["params"]["stride_s"] = round(old * scale, 2)
        return m, f"clip_windower.window_s {old} -> {b['params']['window_s']}", \
            "window length should match clip boundaries better"
    return tw


TWEAKS: dict[str, list[Tweak]] = {
    "temporal": [t_merge_gap_up, t_tracker_age_up, t_add_smoother, t_fps(1.5)],
    "perception": [t_swap_detector("stronger"), t_fps(1.5), t_conf(-0.1), t_tracker_age_up, t_rule_threshold(0.7)],
    "semantic": [t_min_len_up, t_conf(0.1), t_rule_threshold(1.3), t_window(0.5)],
    "cost": [t_swap_detector("cheaper"), t_fps(1 / 1.5)],
}


# ----------------------------------------------------------------------------- policy
def offline_plan(round_no: int, spec: TaskSpec, candidates: list[Candidate], exps: list[ExperimentRecord],
                 reg: ModelRegistry, k: int = 3) -> ExperimentPlan:
    ran_cands = {e.candidate_id for e in exps}
    if round_no == 0:
        base = [c for c in candidates if c.family.value == "baseline"]
        return ExperimentPlan(proposals=[_from_candidate(c) for c in base[:1]])
    if round_no == 1:
        rest = [c for c in candidates if c.id not in ran_cands and c.family.value != "baseline"]
        return ExperimentPlan(proposals=[_from_candidate(c) for c in rest])
    done = [e for e in exps if e.status == ExperimentStatus.succeeded and "model_uri" not in (e.metrics_json or {})]
    if not done:
        return ExperimentPlan(stop=True, stop_reason="no successful experiments to improve on")
    feas = [e for e in done if feasible(e)]
    focus_pool = sorted(feas or done, key=primary, reverse=True)
    seen = {manifest_key(e.config_json["manifest"]) for e in exps if "manifest" in e.config_json}
    proposals: list[Proposal] = []
    analysis: FailureAnalysis | None = None
    for focus in focus_pool[:2]:
        cases = failure_cases(focus, max(MIN_FAILURE_CASES, 10))
        a = diagnose(spec, focus, cases)
        analysis = analysis or a
        order = [c for c, _ in Counter(a.categories).most_common()] + ["temporal", "perception", "semantic"]
        for cat in dict.fromkeys(order):
            for tw in TWEAKS.get(cat, []):
                if len(proposals) >= k:
                    break
                out = tw(copy.deepcopy(focus.config_json["manifest"]), spec, reg)
                if out is None:
                    continue
                m, change, why = out
                key = manifest_key(m)
                if key in seen or validate_manifest(m, reg, allow_placeholder=False):
                    continue
                seen.add(key)
                proposals.append(Proposal(candidate_id=focus.candidate_id, parent_experiment_id=focus.id,
                                          hypothesis=f"[{cat}] {why}", change=change, manifest=m))
        if len(proposals) >= k:
            break
    if not proposals:
        return ExperimentPlan(analysis=analysis, stop=True, stop_reason="no untried single-change experiments left")
    return ExperimentPlan(analysis=analysis, proposals=proposals)


def _from_candidate(c: Candidate) -> Proposal:
    assert c.pipeline is not None
    if c.training:
        return Proposal(candidate_id=c.id, hypothesis=f"{c.description}: {c.rationale or 'expected to beat baseline'}",
                        change="new candidate (fine-tune then evaluate)", manifest=c.pipeline, kind="finetune",
                        training=c.training)
    return Proposal(candidate_id=c.id, hypothesis=f"{c.description}. {c.rationale}".strip(),
                    change="new candidate", manifest=c.pipeline)


def should_stop(spec: TaskSpec, round_best: list[float]) -> tuple[bool, str]:
    """SPEC 7.5: metric >= min_acceptable AND 2 rounds without >1% gain."""
    if not round_best:
        return False, ""
    best = round_best[-1]
    if best >= spec.metric.min_acceptable and len(round_best) >= 3:
        gains = [round_best[i] - round_best[i - 1] for i in range(len(round_best) - 2, len(round_best))]
        if all(g <= 0.01 for g in gains):
            return True, f"best {best:.3f} >= {spec.metric.min_acceptable} and 2 rounds without >1% gain"
    return False, ""


class ExperimentAgent:
    def plan(self, round_no: int, spec: TaskSpec, candidates: list[Candidate], exps: list[ExperimentRecord],
             reg: ModelRegistry, k: int = 3) -> ExperimentPlan:
        if round_no >= 2 and llm_enabled():
            try:
                user = (f"Round {round_no}. Propose at most {k} experiments. Candidates: "
                        f"{json.dumps([c.model_dump(mode='json', exclude={'pipeline'}) for c in candidates])[:4000]}")
                plan = agent_client().run_tool_loop(load_prompt(__file__), user, make_tools(spec, exps, reg),
                                                    ExperimentPlan, max_turns=20)
                plan.mode = "llm"
                return self._check(plan, exps, reg, k)
            except Exception as e:
                log.warning("experiment agent LLM path failed (%s); using offline policy", e)
        return self._check(offline_plan(round_no, spec, candidates, exps, reg, k), exps, reg, k)

    @staticmethod
    def _check(plan: ExperimentPlan, exps: list[ExperimentRecord], reg: ModelRegistry, k: int) -> ExperimentPlan:
        seen = {manifest_key(e.config_json["manifest"]) for e in exps if "manifest" in e.config_json
                and e.config_json.get("kind") == "experiment"}
        good = []
        for p in plan.proposals:
            problems = validate_manifest(p.manifest, reg, allow_placeholder=p.kind == "finetune")
            if problems:
                log.warning("dropping invalid proposal %s: %s", p.candidate_id, problems)
                continue
            if p.kind == "experiment" and FINETUNED_PLACEHOLDER not in json.dumps(p.manifest):
                key = manifest_key(p.manifest)
                if key in seen:
                    continue
                seen.add(key)
            good.append(p)
        plan.proposals = good
        return plan
