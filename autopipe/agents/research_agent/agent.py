"""Research Agent: task spec + data profile -> research notes + 3-6 candidate pipelines."""

from __future__ import annotations

import json
from typing import Any

from autopipe.agents.base import agent_client, llm_enabled, load_prompt, log
from autopipe.agents.catalog import FINETUNED_PLACEHOLDER, latency_per_minute, pick_model, validate_manifest
from autopipe.agents.research_agent.schemas import ResearchOutput
from autopipe.agents.research_agent.tools import make_tools
from autopipe.contracts import Candidate, TaskSpec
from autopipe.contracts.outputs import DataProfile
from autopipe.registry import ModelRegistry


def B(id: str, type: str, inputs: list[str] | None = None, **params: Any) -> dict[str, Any]:  # noqa: A002
    return {"id": id, "type": type, "params": params, "inputs": inputs or []}


def manifest(pid: str, desc: str, blocks: list[dict[str, Any]], outputs: list[str]) -> dict[str, Any]:
    return {"pipeline_id": f"pl_{pid}", "description": desc, "blocks": blocks, "outputs": outputs}


def _fps_for(reg: ModelRegistry, uri: str, spec: TaskSpec, default: float) -> float:
    """Highest fps <= default that keeps a per-frame model under the latency constraint."""
    lim = spec.constraints.max_latency_per_minute_video_s
    if not lim:
        return default
    lat = reg.resolve(uri).latency_on(spec.constraints.deploy_target.value)
    if lat <= 0:
        return default
    return max(0.5, min(default, round(0.95 * lim / (60 * lat), 1)))


def _temporal(spec: TaskSpec, reg: ModelRegistry) -> tuple[list[Candidate], list[str]]:
    h = spec.hints
    classes: list[str] = list(h.get("classes", []))
    label = h.get("event_label") or (spec.output.labels[0] if spec.output.labels else "event")
    dist = h.get("distance_threshold_m")
    notes = []
    a, b = (classes + ["object", "object"])[:2] if len(classes) >= 2 else (classes[0] if classes else "object", None)
    if dist and b:
        rule = f"distance({a}, {b}) < {dist}"
        vlm_prompt = f"Is any {b} within {dist} metres of a {a} in this frame? Answer yes or no."
        sim_rule = f"near({a}, {b}, {round(dist / 1.75, 2)})"  # 1 person-height ~ 1.75 m, no metric geometry
    else:
        rule = f"present({a})" if not b else f"present({a}) and present({b})"
        vlm_prompt = f"Does this frame show: {spec.description.strip()}? Answer yes or no."
        sim_rule = rule
    use_geo = bool(dist) and h.get("calibration") == "sidecar"
    merger = {"label": label, "gap_s": 1.0, "min_len_s": 0.5}
    cands: list[Candidate] = []
    vlm = pick_model(reg, "vlm")
    if vlm:
        fps = 1.0
        cands.append(Candidate(
            id="cand_vlm_zeroshot", family="baseline",
            description="Sample 1 fps, ask a VLM per frame, merge consecutive positives into events",
            blocks=["frame_sampler", "vlm_classifier", "temporal_merger"], expected_cost="low",
            expected_quality="medium",
            rationale=f"Simplest end-to-end approach; {vlm.uri} judges each frame (no geometry, so distance is "
                      "estimated visually).",
            pipeline=manifest("vlm_zeroshot", "VLM per frame baseline", [
                B("sampler", "frame_sampler", fps=fps),
                B("vlm", "vlm_classifier", ["sampler.frames"], model=vlm.uri, prompt=vlm_prompt, sim_rule=sim_rule,
                  classes=classes),
                B("merge", "temporal_merger", ["vlm.hits"], **merger),
            ], ["merge.events"])))
        notes.append(f"- **Baseline**: per-frame VLM ({vlm.uri}). Cheap to build, but no metric geometry and per-call "
                     f"API cost (${vlm.usd_per_call}/frame) adds up on long video.")

    def geo_chain(pid: str, desc: str, det_uri: str, fps: float) -> dict[str, Any]:
        blocks = [B("sampler", "frame_sampler", fps=fps),
                  B("det", "detector", ["sampler.frames"], model=det_uri, classes=classes, conf=0.35),
                  B("trk", "tracker", ["det.boxes"], algo="bytetrack")]
        rule_inputs = ["trk.tracks"]
        if use_geo:
            blocks.append(B("geo", "depth_or_homography", source="sidecar"))
            rule_inputs.append("geo.homography")
        blocks += [B("rule", "rule_engine", rule_inputs, expr=rule),
                   B("merge", "temporal_merger", ["rule.hits"], **merger)]
        return manifest(pid, desc, blocks, ["merge.events"])

    weak = pick_model(reg, "detector", prefer="weakest", classes=classes)
    strong = pick_model(reg, "detector", prefer="strongest", classes=classes)
    if weak:
        cands.append(Candidate(
            id="cand_det_track_geom", family="composition",
            description="Zero-shot detector -> tracker -> ground-plane distance -> rule -> temporal merger",
            blocks=["frame_sampler", "detector", "tracker", "depth_or_homography", "rule_engine", "temporal_merger"],
            expected_cost="low", expected_quality="medium",
            rationale=f"Metric distances from the calibration homography; {weak.uri} is fast but generic.",
            pipeline=geo_chain("det_track_geom", "zero-shot detector composition", weak.uri, 5.0)))
        notes.append(f"- **Composition (zero-shot)**: {weak.uri} at 5 fps + tracking + homography. Explicit geometry "
                     "should beat visual distance guesses; risk: generic detectors merge or miss objects.")
    if strong and (not weak or strong.uri != weak.uri):
        fps = _fps_for(reg, strong.uri, spec, 5.0)
        cands.append(Candidate(
            id="cand_det_strong_geom", family="composition",
            description=f"Strong detector at {fps} fps (budgeted for latency) -> tracker -> geometry -> rule",
            blocks=["frame_sampler", "detector", "tracker", "depth_or_homography", "rule_engine", "temporal_merger"],
            expected_cost="high", expected_quality="high",
            rationale=f"{strong.uri} is accurate but slow ({strong.latency_on(spec.constraints.deploy_target.value)}s "
                      f"per frame on {spec.constraints.deploy_target.value}); fps lowered to meet the latency limit.",
            pipeline=geo_chain("det_strong_geom", "strong detector composition", strong.uri, fps)))
        notes.append(f"- **Composition (strong)**: {strong.uri}, fps reduced to {fps} to fit "
                     f"{spec.constraints.max_latency_per_minute_video_s}s per video-minute. Risk: low fps fragments "
                     "short events.")
        cands.append(Candidate(
            id="cand_finetune_detector", family="finetune",
            description="Fine-tune a small detector on auto-labelled frames from the strong detector, then compose",
            blocks=["auto_labeler", "finetune_detector", "frame_sampler", "detector", "tracker",
                    "depth_or_homography", "rule_engine", "temporal_merger"],
            expected_cost="medium", expected_quality="high", requires=["auto_labels>=1000"],
            rationale="Distil the strong-but-slow teacher into a fast student so 5 fps fits the latency budget.",
            training={"teacher": strong.uri, "classes": classes, "model_name": f"det-{spec.task_id[4:24]}-ft",
                      "fps": 5.0, "min_auto_labels": 1000},
            pipeline=geo_chain("finetune_detector", "fine-tuned detector composition", FINETUNED_PLACEHOLDER, 5.0)))
        notes.append(f"- **Fine-tune**: auto-label training clips (never eval clips) with {strong.uri} and train a "
                     "small detector head; expected to keep most of the teacher's accuracy at a fraction of the cost.")
    return cands, notes


def _classification(spec: TaskSpec, reg: ModelRegistry) -> tuple[list[Candidate], list[str]]:
    h = spec.hints
    classes = list(h.get("classes", ["object", "gripper"]))
    obj, grip = (classes + ["gripper"])[:2]
    succ, fail = h.get("success_label", "success"), h.get("failure_label", "failure")
    exprs = {"main": f"rise({obj}) > 0.06", "gripper_up": f"rise({grip}) > 0.04"}
    loc = {"mode": "episode_outcome", "success_channel": "main", "fallback_channel": "gripper_up",
           "final_window_s": 1.0, "success_label": succ, "failure_label": fail}
    cands, notes = [], []
    vlm = pick_model(reg, "vlm")
    if vlm:
        cands.append(Candidate(
            id="cand_vlm_per_frame", family="baseline",
            description="Ask a VLM per frame whether the object is held up by the gripper; outcome from the last second",
            blocks=["frame_sampler", "vlm_classifier", "event_localizer"], expected_cost="low",
            pipeline=manifest("vlm_per_frame", "VLM baseline", [
                B("sampler", "frame_sampler", fps=2.0),
                B("vlm", "vlm_classifier", ["sampler.frames"], model=vlm.uri,
                  prompt=f"Is the {obj} lifted off the table and held by the {grip}? Answer yes or no.",
                  sim_rule=f"y({obj}) < 0.68", classes=classes),
                B("loc", "event_localizer", ["vlm.hits"], mode="episode_outcome", success_label=succ,
                  failure_label=fail),
            ], ["loc.outcome"])))
        notes.append(f"- **Baseline**: per-frame VLM ({vlm.uri}); failure time = last held->not-held change.")
    for cid, prefer in (("cand_det_rules_fast", "weakest"), ("cand_det_rules_strong", "strongest")):
        det = pick_model(reg, "detector", prefer=prefer, classes=classes)
        if det is None or any(c.pipeline and det.uri in json.dumps(c.pipeline) for c in cands):
            continue
        fps = 5.0 if spec.constraints.max_latency_per_item_s is None else max(1.0, min(5.0, round(
            0.9 * spec.constraints.max_latency_per_item_s / max(1e-3, det.latency_on(
                spec.constraints.deploy_target.value)) / max(1.0, spec.input.typical_duration_s or 8), 1)))
        cands.append(Candidate(
            id=cid, family="composition",
            description=f"{det.uri} -> rise() rules for object and gripper -> episode outcome localiser",
            blocks=["frame_sampler", "detector", "rule_engine", "smoother", "event_localizer"],
            expected_cost="medium" if det.tier == "strong" else "low",
            pipeline=manifest(cid[5:], "detector + rules", [
                B("sampler", "frame_sampler", fps=fps),
                B("det", "detector", ["sampler.frames"], model=det.uri, classes=classes, conf=0.3),
                B("rule", "rule_engine", ["det.boxes"], exprs=exprs),
                B("loc", "event_localizer", ["rule.hits"], **loc),
            ], ["loc.outcome"])))
        notes.append(f"- **Composition**: {det.uri} at {fps} fps; object 'lifted' = it rose above its resting height; "
                     "failure time from the drop or the empty gripper rising.")
    return cands, notes


def _detection(spec: TaskSpec, reg: ModelRegistry) -> tuple[list[Candidate], list[str]]:
    classes = list(spec.hints.get("classes") or spec.output.labels)
    cands, notes = [], []
    dets = [e for e in reg.list("detector", available_only=True) if e.backend != "blob_head"]
    gapish = any(w in " ".join(classes + [spec.description.lower()]) for w in ("empty", "gap", "missing"))
    pool = [e for e in dets if (gapish and e.backend in ("dark_regions", "shelf_gaps"))] or \
           [e for e in dets if e.backend in ("motion_fg", "color_seg", "ultralytics")]
    pool.sort(key=lambda e: {"weak": 0, "standard": 1, "strong": 2}[e.tier])
    for i, e in enumerate(pool[:3]):
        fam = "baseline" if i == 0 else "composition"
        cid = f"cand_{e.name.replace('-', '_')}"
        cands.append(Candidate(
            id=cid, family=fam, description=f"{e.uri}: {e.description.strip()[:120]}",
            blocks=["frame_sampler", "detector"], expected_cost="low",
            pipeline=manifest(cid[5:], e.description.strip()[:80], [
                B("sampler", "frame_sampler", fps=1.0),
                B("det", "detector", ["sampler.frames"], model=e.uri, classes=classes, conf=0.3),
            ], ["det.boxes"])))
        notes.append(f"- {'Baseline' if fam == 'baseline' else 'Candidate'}: {e.uri} ({e.tier}).")
    if len(cands) < 3 and cands:
        base = cands[-1]
        assert base.pipeline is not None
        p = json.loads(json.dumps(base.pipeline))
        p["pipeline_id"] = "pl_lowconf"
        p["blocks"][1]["params"]["conf"] = 0.1
        cands.append(Candidate(id="cand_lowconf", family="composition", description=f"{base.id} with a lower "
                               "confidence threshold (recall-oriented)", blocks=base.blocks, pipeline=p))
        notes.append("- Variant with a lower confidence threshold to trade precision for recall (helps mAP).")
    return cands, notes


def _retrieval(spec: TaskSpec, reg: ModelRegistry) -> tuple[list[Candidate], list[str]]:
    k = int(spec.metric.primary.split("@")[1]) if "@" in spec.metric.primary else 5
    w = float(spec.hints.get("window_s", 2.0))
    cands, notes = [], []
    cap = pick_model(reg, "captioner")
    bow = pick_model(reg, "embedder_text", prefer="strongest")
    if cap and bow:
        cands.append(Candidate(
            id="cand_caption_search", family="baseline",
            description="Caption every window with a VLM, then match query text against captions",
            blocks=["clip_windower", "vlm_captioner", "caption_embedder", "text_embedder", "vector_index"],
            pipeline=manifest("caption_search", "caption then text search", [
                B("win", "clip_windower", window_s=w, stride_s=w, fps=4.0),
                B("cap", "vlm_captioner", ["win.windows"], model=cap.uri),
                B("emb", "caption_embedder", ["cap.captions"], model=bow.uri),
                B("q", "text_embedder", model=bow.uri),
                B("idx", "vector_index", ["emb.embeddings", "q.query_embeddings"], k=k),
            ], ["idx.retrieval"])))
        notes.append(f"- **Baseline**: caption windows with {cap.uri} and search captions with {bow.uri}.")
    vid = pick_model(reg, "embedder_video")
    kw = next((e for e in reg.list("embedder_text", available_only=True) if e.backend == "keyword_proj"), None)
    if vid and kw:
        for cid, ws in (("cand_joint_embed", w), ("cand_joint_embed_short", w / 2)):
            cands.append(Candidate(
                id=cid, family="composition",
                description=f"Joint video/text embedding ({vid.uri} + {kw.uri}), {ws}s windows",
                blocks=["clip_windower", "video_clip_embedder", "text_embedder", "vector_index"],
                pipeline=manifest(cid[5:], "joint embedding search", [
                    B("win", "clip_windower", window_s=ws, stride_s=ws, fps=4.0),
                    B("emb", "video_clip_embedder", ["win.windows"], model=vid.uri),
                    B("q", "text_embedder", model=kw.uri),
                    B("idx", "vector_index", ["emb.embeddings", "q.query_embeddings"], k=k),
                ], ["idx.retrieval"])))
        notes.append(f"- **Composition**: embed windows ({vid.uri}) and queries ({kw.uri}) into one space.")
    return cands, notes


def _extraction(spec: TaskSpec, reg: ModelRegistry) -> tuple[list[Candidate], list[str]]:
    asr = next((e for e in reg.list("asr", available_only=True)
                if (e.backend == "sidecar_vtt") == (spec.hints.get("captions") == "sidecar")), None) or \
        pick_model(reg, "asr")
    cands, notes = [], []
    extractors = sorted(reg.list("extractor", available_only=True), key=lambda e: {"weak": 0, "standard": 1,
                                                                                  "strong": 2}[e.tier])
    if asr is None:
        return [], ["- No speech-to-text model is available; cannot build candidates."]
    variants: list[tuple[Any, dict[str, Any], str]] = []
    for ex in extractors:
        if ex.backend == "patterns":
            variants.append((ex, {"granularity": "sentence"}, "one item per sentence"))
            variants.append((ex, {"granularity": "turn"}, "one item per speaker turn"))
            variants.append((ex, {"granularity": "speaker_block"}, "one item per block of turns by one speaker"))
        else:
            variants.append((ex, {}, "default instruction"))
            variants.append((ex, {"instruction": "Only explicit commitments or requests with a clear owner."},
                             "stricter instruction"))
    for i, (ex, params, what) in enumerate(variants):
        cid = f"cand_{ex.name.replace('-', '_')}_{i}"
        cands.append(Candidate(
            id=cid, family="baseline" if i == 0 else "composition",
            description=f"{asr.uri} transcript -> {ex.uri} ({what})",
            blocks=["audio_extractor", "asr", "llm_extractor"],
            pipeline=manifest(cid[5:], "transcribe then extract", [
                B("audio", "audio_extractor"),
                B("asr", "asr", ["audio.audio"], model=asr.uri),
                B("ext", "llm_extractor", ["asr.transcript"], model=ex.uri, **params),
            ], ["ext.items"])))
        notes.append(f"- {'Baseline' if i == 0 else 'Candidate'}: {asr.uri} + {ex.uri} ({what}).")
    if len(cands) < 3:
        notes.append("- Only the pattern extractor is available offline; an LLM extractor (claude-extractor) "
                     "becomes a candidate when Anthropic credentials are configured.")
    return cands, notes


BUILDERS = {"temporal_events": _temporal, "classification": _classification, "detection": _detection,
            "retrieval": _retrieval, "extraction": _extraction}


def offline_research(spec: TaskSpec, profile: DataProfile, reg: ModelRegistry) -> ResearchOutput:
    cands, notes = BUILDERS[spec.output.type.value](spec, reg)
    target = spec.constraints.deploy_target.value
    lines = [f"# Research notes: {spec.title}", "",
             f"Output type `{spec.output.type.value}`, metric `{spec.metric.primary}` (bar {spec.metric.min_acceptable}), "
             f"deploy target `{target}`.", "", "## Approaches", *notes, "", "## Cost estimates", "",
             "| candidate | family | est. latency s / video-min |", "|---|---|---|"]
    for c in cands:
        lat = latency_per_minute(c.pipeline or {}, reg, target)
        lines.append(f"| {c.id} | {c.family.value} | {lat:.1f} |")
    lines += ["", "Sources: AutoPipe model registry and block library (offline mode: no web/paper search)."]
    return ResearchOutput(notes_md="\n".join(lines), candidates=cands)


class ResearchAgent:
    def run(self, spec: TaskSpec, profile: DataProfile, reg: ModelRegistry) -> ResearchOutput:
        out: ResearchOutput | None = None
        if llm_enabled():
            try:
                out = agent_client().run_tool_loop(
                    load_prompt(__file__), "Propose candidate pipelines for this task.",
                    make_tools(spec, profile, reg), ResearchOutput, max_turns=20)
                out.mode = "llm"
            except Exception as e:  # fall back rather than stall the run
                log.warning("research agent LLM path failed (%s); using offline policy", e)
        if out is None:
            out = offline_research(spec, profile, reg)
        return check_candidates(out, reg)


def check_candidates(out: ResearchOutput, reg: ModelRegistry) -> ResearchOutput:
    """Drop candidates with invalid pipelines; require >= 3 and a baseline."""
    good = []
    for c in out.candidates:
        problems = validate_manifest(c.pipeline or {}, reg) if c.pipeline else ["no pipeline"]
        if problems:
            out.notes_md += f"\n\n- Dropped `{c.id}`: {'; '.join(problems)[:300]}"
            continue
        good.append(c)
    if not any(c.family.value == "baseline" for c in good):
        raise ValueError("research produced no valid baseline candidate")
    if len(good) < 3:
        raise ValueError(f"research produced only {len(good)} valid candidates (need >= 3)")
    out.candidates = good
    return out
