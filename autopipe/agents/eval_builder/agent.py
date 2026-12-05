"""Eval Builder: stratified eval subset -> strong auto-labels -> human review -> frozen eval_vN."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from autopipe.agents.base import log
from autopipe.agents.catalog import TIER_RANK
from autopipe.agents.eval_builder.schemas import ReviewDecision, ReviewSummary
from autopipe.agents.research_agent.agent import BUILDERS
from autopipe.contracts import PipelineManifest, TaskSpec
from autopipe.contracts.outputs import DataProfile
from autopipe.evals.harness import result_to_prediction
from autopipe.evals.versioning import EvalItem, EvalSet, LabelStatus, media_content_hash
from autopipe.pipelines.runtime import run_pipeline
from autopipe.registry import ModelRegistry

FINETUNE_TYPES = {"temporal_events", "classification"}
MAX_REVIEW = 50
MIN_REVIEW = 20


def select_eval_files(spec: TaskSpec, profile: DataProfile, seed: int = 0) -> tuple[list[str], list[str]]:
    """Stratified split of profiled files into (eval, train_pool)."""
    files = [f["file"] for f in profile.files if f.get("kind") in ("video", "image")]
    if spec.output.type.value not in FINETUNE_TYPES or len(files) < 8:
        return files, []
    n_eval = min(max(len(files) // 2, 1), 200)
    strata: dict[str, list[str]] = defaultdict(list)
    for f in profile.files:
        if f["file"] in files:
            strata[f.get("stratum", "default")].append(f["file"])
    rng = np.random.default_rng(seed)
    pools = {k: list(rng.permutation(sorted(v))) for k, v in sorted(strata.items())}
    chosen: list[str] = []
    while len(chosen) < n_eval and any(pools.values()):
        for k in sorted(pools):
            if pools[k] and len(chosen) < n_eval:
                chosen.append(str(pools[k].pop()))
    return sorted(chosen), sorted(f for f in files if f not in chosen)


def labeler_pipeline(spec: TaskSpec, reg: ModelRegistry) -> PipelineManifest:
    """The strongest pipeline we can build, ignoring cost/latency (eval labelling is small)."""
    unconstrained = spec.model_copy(deep=True)
    unconstrained.constraints.max_latency_per_minute_video_s = None
    unconstrained.constraints.max_latency_per_item_s = None
    cands, _ = BUILDERS[spec.output.type.value](unconstrained, reg)
    cands = [c for c in cands if c.training is None and c.pipeline]

    def strength(c: Any) -> tuple[int, int]:
        tiers = []
        for b in c.pipeline["blocks"]:
            m = b.get("params", {}).get("model")
            if isinstance(m, str) and m.startswith("registry://"):
                tiers.append(TIER_RANK.get(reg.resolve(m).tier, 1))
        return (min(tiers) if tiers else 0, int(c.family.value == "composition"))

    best = max(cands, key=strength)
    m = json.loads(json.dumps(best.pipeline))
    for b in m["blocks"]:  # quality over speed
        if b["type"] == "frame_sampler":
            b["params"]["fps"] = max(float(b["params"].get("fps", 2.0)), 5.0)
        if b["type"] == "tracker":
            b["params"]["max_age_s"] = 3.0
        if b["type"] == "temporal_merger":
            b["params"]["gap_s"] = max(float(b["params"].get("gap_s", 1.0)), 1.6)
    m["pipeline_id"] = "pl_auto_labeler"
    return PipelineManifest.model_validate(m)


class EvalBuilder:
    def __init__(self, reg: ModelRegistry):
        self.reg = reg

    def draft(self, spec: TaskSpec, profile: DataProfile, data_dir: str | Path, workdir: Path,
              user_labels: dict[str, Any] | None = None, seed: int = 0) -> tuple[EvalSet, list[str], dict[str, Any]]:
        """Return (draft eval set, train-pool media paths, info)."""
        data = Path(data_dir).resolve()
        ot = spec.output.type.value
        eval_files, train_files = select_eval_files(spec, profile, seed)
        labeler = labeler_pipeline(spec, self.reg)
        info: dict[str, Any] = {"labeler_pipeline": labeler.model_dump(mode="json"), "auto_label_api_usd": 0.0}
        items: list[EvalItem] = []
        if ot == "retrieval":
            items.append(self._retrieval_item(spec, data, labeler, workdir, user_labels, info))
        else:
            for f in eval_files:
                media = data / f
                res = run_pipeline(labeler, media, registry=self.reg, deploy_target=spec.constraints.deploy_target,
                                   seed=seed, workdir=workdir / "autolabel")
                info["auto_label_api_usd"] += res.cost.api_usd
                pred = result_to_prediction(ot, res)
                stratum = next((x.get("stratum", "default") for x in profile.files if x["file"] == f), "default")
                items.append(EvalItem(item_id=Path(f).stem, media=str(media), media_hash=media_content_hash(media),
                                      labels=pred, auto_labels=pred, stratum=stratum))
        n_review = min(len(items), MAX_REVIEW)
        # review sample: round-robin over strata so the human sees every kind of clip
        by_stratum: dict[str, list[EvalItem]] = defaultdict(list)
        for it in items:
            by_stratum[it.stratum].append(it)
        picked = 0
        while picked < n_review:
            for k in sorted(by_stratum):
                if by_stratum[k] and picked < n_review:
                    by_stratum[k].pop(0).needs_review = True
                    picked += 1
        es = EvalSet(task_id=spec.task_id, output_type=ot, items=items,
                     notes=[f"auto-labelled with {labeler.pipeline_id}; {n_review} item(s) queued for review"])
        if n_review < MIN_REVIEW:
            es.notes.append(f"only {n_review} item(s) available for review (spec asks for 20-50)")
        return es, [str(data / f) for f in train_files], info

    def _retrieval_item(self, spec: TaskSpec, data: Path, labeler: PipelineManifest, workdir: Path,
                        user_labels: dict[str, Any] | None, info: dict[str, Any]) -> EvalItem:
        corpus = (user_labels or {}).get("__corpus__") or {}
        queries = [q["query"] for q in corpus.get("queries", [])]
        auto: dict[str, Any]
        if not queries:
            # no user queries: caption windows and turn distinct captions into queries
            from autopipe.agents.catalog import pick_model
            from autopipe.blocks.base import RunContext
            from autopipe.blocks.ingest import ClipWindower
            from autopipe.blocks.reasoning import VLMCaptioner

            ctx = RunContext(registry=self.reg, workdir=workdir)
            wins = ClipWindower("win", {"window_s": float(spec.hints.get("window_s", 2.0)),
                                        "stride_s": float(spec.hints.get("window_s", 2.0))}, ctx)(media=str(data))
            cap_model = pick_model(self.reg, "captioner")
            caps = VLMCaptioner("cap", {"model": cap_model.uri if cap_model else "registry://captioner-sim"},
                                ctx)(windows=wins["windows"])["captions"]
            groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for c in caps:
                groups[c.text].append({"item": c.source, "start_s": c.start_s, "end_s": c.end_s})
            auto = {"queries": [{"query": f"clip of {t}", "relevant": r} for t, r in sorted(groups.items())]}
            info["auto_label_api_usd"] += ctx.cost.api_usd
        else:
            res = run_pipeline(labeler, data, registry=self.reg, extra_inputs={"queries": queries},
                               workdir=workdir / "autolabel")
            pred = result_to_prediction("retrieval", res)
            auto = {"queries": [{"query": r["query"], "relevant": [{k: h[k] for k in ("item", "start_s", "end_s")}
                                                                    for h in r["hits"][:1]]}
                                for r in pred["results"]]}
        return EvalItem(item_id="corpus", media=str(data), media_hash=media_content_hash(data), labels=auto,
                        auto_labels=auto, inputs={"queries": [q["query"] for q in auto["queries"]]})

    @staticmethod
    def apply_review(es: EvalSet, decisions: list[ReviewDecision]) -> ReviewSummary:
        by_id = {i.item_id: i for i in es.items}
        acc = fix = rej = 0
        dis: list[dict[str, Any]] = []
        for d in decisions:
            it = by_id.get(d.item_id)
            if it is None:
                raise KeyError(f"unknown eval item {d.item_id}")
            if d.action == "accept":
                it.status = LabelStatus.accepted
                acc += 1
            elif d.action == "reject":
                it.status = LabelStatus.rejected
                rej += 1
            else:
                if d.labels is None:
                    raise ValueError(f"fix for {d.item_id} needs labels")
                it.labels = d.labels
                if it.item_id == "corpus" and "queries" in d.labels:
                    it.inputs = {"queries": [q["query"] for q in d.labels["queries"]]}
                it.status = LabelStatus.fixed
                fix += 1
                dis.append({"item_id": it.item_id, "auto": it.auto_labels, "human": d.labels})
        reviewed = acc + fix
        agreement = acc / reviewed if reviewed else 1.0
        es.agreement = agreement
        log.info("gate1 review: %d accepted, %d fixed, %d rejected (agreement %.2f)", acc, fix, rej, agreement)
        return ReviewSummary(reviewed=reviewed, accepted=acc, fixed=fix, rejected=rej, agreement=agreement,
                             disagreements=dis[:20])
