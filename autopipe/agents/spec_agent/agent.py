"""Spec Agent: free text + data profile (+ optional labels) -> Task Spec."""

from __future__ import annotations

import json
import re
from typing import Any

from autopipe.agents.base import agent_client, llm_enabled, load_prompt
from autopipe.agents.spec_agent.schemas import SpecDraft
from autopipe.agents.spec_agent.tools import make_tools
from autopipe.contracts import TaskSpec
from autopipe.contracts.outputs import DataProfile

KNOWN_CLASSES = ["person", "forklift", "truck", "car", "pallet", "object", "gripper", "ball", "box", "helmet",
                 "vehicle", "bicycle", "dog", "cat"]
PLURALS = {"people": "person", "persons": "person", "workers": "person", "worker": "person", "pedestrians": "person",
           "forklifts": "forklift", "objects": "object", "grippers": "gripper"}

DEFAULT_BUDGET = {"gpu_hours": 10, "api_usd": 25, "wall_clock_hours": 12}


def _slug(s: str, n: int = 40) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")[:n] or "task"


def infer_output_type(desc: str, profile: DataProfile, labels: dict[str, Any] | None) -> str:
    if labels:
        sample = next(iter(labels.values()))
        for key, ot in (("events", "temporal_events"), ("boxes", "detection"), ("queries", "retrieval"),
                        ("items", "extraction"), ("label", "classification")):
            if key in sample:
                return ot
    d = desc.lower()
    if re.search(r"\b(search|query|queries|find (the )?clips?|retriev)", d):
        return "retrieval"
    if re.search(r"action items?|extract|list (all|every|the)", d):
        return "extraction"
    if re.search(r"success|fail|whether|classif|which (kind|type)|is it", d):
        return "classification"
    if re.search(r"\b(box|boxes|bounding|locate|where (is|are)|detect)", d) and profile.modalities.get("video", 0) == 0:
        return "detection"
    if re.search(r"moment|when|timestamp|every time|flag|alert|event", d):
        return "temporal_events"
    return "detection" if profile.modalities.get("image") else "temporal_events"


def infer_classes(desc: str, labels: dict[str, Any] | None) -> list[str]:
    found: list[str] = []
    words = re.findall(r"[a-z]+", desc.lower())
    for w in words:
        c = PLURALS.get(w, w)
        if c in KNOWN_CLASSES and c not in found:
            found.append(c)
    if re.search(r"\bgrasp|gripper|robot arm", desc.lower()):
        for c in ("object", "gripper"):
            if c not in found:
                found.append(c)
    if labels:
        for v in list(labels.values())[:20]:
            for b in v.get("boxes", []):
                if b.get("label") and b["label"] not in found and b["label"] in KNOWN_CLASSES:
                    found.append(b["label"])
    return found


def offline_draft(description: str, profile: DataProfile, labels: dict[str, Any] | None = None,
                  overrides: dict[str, Any] | None = None) -> SpecDraft:
    ot = infer_output_type(description, profile, labels)
    classes = infer_classes(description, labels)
    if ot == "detection" and labels:
        classes = []  # use the label vocabulary instead
    assumptions, questions = [], []
    hints: dict[str, Any] = {}
    out_labels: list[str] = []
    if classes and ot not in ("extraction", "retrieval"):
        hints["classes"] = classes
    m = re.search(r"(\d+(?:\.\d+)?)\s*(m|meters?|metres?)\b", description.lower())
    if m:
        hints["distance_threshold_m"] = float(m.group(1))
    files = profile.files
    if any(any(s.endswith(".calib.json") for s in f.get("sidecars", [])) for f in files):
        hints["calibration"] = "sidecar"
    if any(any(s.endswith(".vtt") for s in f.get("sidecars", [])) for f in files):
        hints["captions"] = "sidecar"
    if labels:
        sample_labels = sorted({e["label"] for v in labels.values() for e in v.get("events", [])} |
                               {b["label"] for v in labels.values() for b in v.get("boxes", [])
                                if ot == "detection"} |
                               {v["label"] for v in labels.values() if isinstance(v.get("label"), str)})
        out_labels = sample_labels
        assumptions.append(f"label vocabulary taken from the {len(labels)} provided labelled examples: {sample_labels}")
    modality = ("image" if profile.modalities.get("image") and not profile.modalities.get("video") else
                "multimodal" if hints.get("captions") or profile.audio_present else "video")
    durations = [f["duration_s"] for f in files if f.get("duration_s")]
    fpss = [f["fps"] for f in files if f.get("fps") and f.get("kind") == "video"]
    fmt = (files[0]["file"].rsplit(".", 1)[-1] if files else "mp4")
    schema: dict[str, str]
    if ot == "temporal_events":
        label = out_labels[0] if out_labels else ("_".join(classes[:2]) + "_proximity" if len(classes) >= 2 and
                                                  "distance_threshold_m" in hints else _slug(description, 30))
        hints["event_label"] = label
        out_labels = [label]
        schema = {"start_s": "float", "end_s": "float", "label": "str", "confidence": "float",
                  "evidence_clip_uri": "str"}
        metric = {"primary": "event_f1@iou0.5", "secondary": ["precision", "recall", "latency_p95_ms"],
                  "min_acceptable": 0.75}
        if "distance_threshold_m" in hints and "calibration" not in hints:
            questions.append("Distances need camera calibration. Can you provide 4 floor points with known "
                             "metre coordinates per camera?")
        questions.append("Should very brief contacts (under 0.5 s) count as separate alerts?")
        assumptions.append("events closer than 1 s apart are treated as one alert")
    elif ot == "detection":
        schema = {"x1": "float", "y1": "float", "x2": "float", "y2": "float", "label": "str", "confidence": "float"}
        metric = {"primary": "map@0.5", "secondary": ["precision", "recall"], "min_acceptable": 0.6}
        if not out_labels:
            out_labels = classes or [_slug(description, 20)]
        hints.setdefault("classes", out_labels)
    elif ot == "classification":
        schema = {"label": "str", "confidence": "float", "time_s": "float"}
        metric = {"primary": "accuracy", "secondary": ["macro_f1", "mean_time_error"], "min_acceptable": 0.85}
        if not out_labels:
            out_labels = ["success", "failure"] if "success" in description.lower() else ["positive", "negative"]
        if "success" in out_labels:
            hints.update({"success_label": "success", "failure_label": "failure"})
    elif ot == "retrieval":
        schema = {"item": "str", "start_s": "float", "end_s": "float", "score": "float"}
        km = re.search(r"top[\s-]*(\d+)", description.lower())
        k = int(km.group(1)) if km else 5
        metric = {"primary": f"recall@{k}", "secondary": ["mrr"], "min_acceptable": 0.6}
        hints.update({"window_s": 2.0, "corpus": True})
    else:
        schema = {"text": "str", "speaker": "str", "time_s": "float"}
        metric = {"primary": "judge_f1", "secondary": ["precision", "recall"], "min_acceptable": 0.6}
        if "captions" not in hints:
            questions.append("Do recordings come with captions/transcripts, or should we transcribe the audio?")
    title = description.strip().split(".")[0][:70]
    spec: dict[str, Any] = {
        "task_id": f"tsk_{_slug(title, 32)}",
        "title": title if len(title) >= 3 else "Untitled task",
        "description": description.strip(),
        "modality": modality,
        "input": {"format": fmt, "typical_duration_s": round(sum(durations) / len(durations), 1) if durations else None,
                  "fps": round(sum(fpss) / len(fpss), 1) if fpss else None},
        "output": {"type": ot, "schema": schema, "labels": out_labels},
        "metric": metric,
        "constraints": {"deploy_target": "gpu_t4" if modality != "image" else "cpu"},
        "budget": DEFAULT_BUDGET,
        "hints": hints,
    }
    if ot == "temporal_events":
        spec["constraints"].update({"max_latency_per_minute_video_s": 30, "max_cost_per_hour_video_usd": 0.5})
    if overrides:
        for key, val in overrides.items():
            if isinstance(val, dict) and isinstance(spec.get(key), dict):
                spec[key] = {**spec[key], **val}
            else:
                spec[key] = val
    assumptions.append(f"budget defaults used: {spec['budget']}" if not (overrides or {}).get("budget")
                       else "budget from the request")
    return SpecDraft(task_spec=TaskSpec.model_validate(spec), questions=questions[:3], assumptions=assumptions)


class SpecAgent:
    def run(self, description: str, profile: DataProfile, labels: dict[str, Any] | None = None,
            overrides: dict[str, Any] | None = None, feedback: list[dict[str, Any]] | None = None) -> SpecDraft:
        if llm_enabled():
            client = agent_client()
            user = (f"Customer request:\n{description}\n\nSpec overrides from the customer (keep these): "
                    f"{json.dumps(overrides or {})}\n")
            if feedback:
                user += ("\nThe previous spec produced labels that the customer disagreed with. Revise the spec to "
                         f"remove the ambiguity. Disagreements:\n{json.dumps(feedback)[:6000]}\n")
            draft = client.run_tool_loop(load_prompt(__file__), user, make_tools(profile, labels), SpecDraft)
            draft.mode = "llm"
            return draft
        draft = offline_draft(description, profile, labels, overrides)
        if feedback:
            draft.assumptions.append(f"revised after {len(feedback)} label disagreement(s); offline mode keeps the "
                                     "spec and relies on the reviewer's corrections")
        return draft
