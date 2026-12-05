"""Reasoning blocks: rule_engine, vlm_classifier, vlm_captioner, llm_extractor, asr."""

from __future__ import annotations

import re
import zlib
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np
from pydantic import BaseModel, Field

from autopipe.blocks.backends.detectors import BACKENDS as DET_BACKENDS
from autopipe.blocks.base import Block, BlockParams, register_block
from autopipe.blocks.rules import SceneObject, SceneState, compile_rule, evaluate, foot, to_ground
from autopipe.contracts.outputs import ExtractedItem
from autopipe.media import encode_jpeg
from autopipe.pipelines.types import (
    AudioData,
    Caption,
    Frame,
    FrameDetections,
    Hits,
    Track,
    TranscriptSegment,
    Window,
)

# ============================================================================ rule_engine


class RuleParams(BlockParams):
    expr: str | None = None
    exprs: dict[str, str] = Field(default_factory=dict)  # named channels
    time_tolerance_s: float = 0.26


@register_block
class RuleEngine(Block):
    type_name = "rule_engine"
    description = ("Evaluate rule expressions (e.g. 'distance(person, forklift) < 2.0') at every timestamp over "
                   "tracks or raw boxes; ground-plane metres when a homography is connected.")
    inputs = {"tracks": "tracks", "boxes": "boxes", "homography": "homography"}
    optional_inputs = {"tracks", "boxes", "homography"}
    outputs = {"hits": "hits"}
    Params = RuleParams

    def run(self, tracks: list[Track] | None = None, boxes: list[FrameDetections] | None = None,
            homography: np.ndarray | None = None) -> dict[str, Any]:
        p: RuleParams = self.params  # type: ignore[assignment]
        exprs = dict(p.exprs)
        if p.expr:
            exprs["main"] = p.expr
        if not exprs:
            raise ValueError("rule_engine needs `expr` or `exprs`")
        trees = {k: compile_rule(v) for k, v in exprs.items()}
        if tracks is None and boxes is None:
            raise ValueError("rule_engine needs tracks or boxes")
        states = _states_from(tracks, boxes, p.time_tolerance_s)
        chans: dict[str, list[float]] = {k: [] for k in trees}
        history: dict[str, float] = {}
        for st in states:
            for o in st.objects:  # lowest centre-y per label so far (larger y = lower in the frame)
                cy = (o.det.y1 + o.det.y2) / 2 / max(1, st.height)
                history[o.label] = max(history.get(o.label, cy), cy)
            st.history = history
            if homography is not None:
                for o in st.objects:
                    o.ground = to_ground(homography, foot(o.det))
            for k, tr in trees.items():
                v = evaluate(tr, st)
                chans[k].append(float(bool(v)) if isinstance(v, bool) else float(v))
        w = states[0].width if states else 0
        h = states[0].height if states else 0
        return {"hits": Hits([s.t for s in states], chans, w, h)}


def _states_from(tracks: list[Track] | None, boxes: list[FrameDetections] | None, tol: float) -> list[SceneState]:
    if boxes is not None and tracks is None:
        return [SceneState(fd.t, [SceneObject(d.label, d) for d in fd.dets], fd.width, fd.height) for fd in boxes]
    assert tracks is not None
    times = getattr(tracks, "times", None) or sorted({round(t, 6) for tr in tracks for t, _ in tr.obs})
    size = getattr(tracks, "size", (0, 0))
    states = []
    for t in times:
        objs = []
        for tr in tracks:
            d = tr.at(t, tol / 2)
            if d is not None:
                objs.append(SceneObject(tr.label, d))
        states.append(SceneState(t, objs, size[0], size[1]))
    return states


# ============================================================================ vlm_classifier


class VLMParams(BlockParams):
    model: str
    prompt: str
    sim_rule: str | None = None  # used only by the offline simulator backend
    classes: list[str] = Field(default_factory=list)  # perception classes for the simulator
    max_frames: int = 2000


class VLMAnswer(BaseModel):
    answer: bool
    confidence: float = Field(ge=0, le=1)
    reason: str


@register_block
class VLMClassifier(Block):
    type_name = "vlm_classifier"
    description = "Ask a vision-language model a yes/no question about each frame; outputs P(yes) per timestamp."
    inputs = {"frames": "frames"}
    outputs = {"hits": "hits"}
    Params = VLMParams

    def run(self, frames: list[Frame]) -> dict[str, Any]:
        p: VLMParams = self.params  # type: ignore[assignment]
        entry = self.ctx.registry.resolve(p.model)
        ok, why = entry.available()
        if not ok:
            raise RuntimeError(f"model {entry.uri} unavailable: {why}")
        frames = frames[: p.max_frames]
        if entry.backend == "anthropic":
            scores, usd = _claude_yes_no(entry, frames, p.prompt)
            self.ctx.cost.charge(entry.uri, len(frames), 0.0, entry.latency_on(self.ctx.deploy_target))
            self.ctx.cost.api_usd += usd
        elif entry.backend == "vlm_sim":
            if not p.sim_rule:
                raise ValueError("the vlm-sim backend needs `sim_rule` (what the simulated VLM 'understands')")
            scores = _sim_yes_no(self.ctx, entry, frames, p.sim_rule, p.classes)
            self.ctx.cost.charge(entry.uri, len(frames), entry.usd_per_call, entry.latency_on(self.ctx.deploy_target))
        else:
            raise ValueError(f"unknown vlm backend {entry.backend}")
        h, w = frames[0].image.shape[:2] if frames else (0, 0)
        return {"hits": Hits([f.t for f in frames], {"main": scores}, w, h)}


def _claude_yes_no(entry: Any, frames: list[Frame], prompt: str) -> tuple[list[float], float]:
    from autopipe.llm import ClaudeClient, image_block

    client = ClaudeClient(model=entry.params.get("model", "claude-opus-5-5"), effort=entry.params.get("effort", "low"))
    scores = []
    system = ("You inspect single video frames. Answer the user's yes/no question about the frame. "
              "Give a calibrated confidence in your answer.")
    for f in frames:
        img = f.image
        if img.shape[1] > 768:
            img = cv2.resize(img, (768, int(img.shape[0] * 768 / img.shape[1])))
        ans = client.ask_json(system, [image_block(encode_jpeg(img)), {"type": "text", "text": prompt}], VLMAnswer,
                              max_tokens=int(entry.params.get("max_tokens", 1024)))
        scores.append(ans.confidence if ans.answer else 1 - ans.confidence)
    return scores, client.usage.usd


def _sim_yes_no(ctx: Any, entry: Any, frames: list[Frame], rule: str, classes: list[str]) -> list[float]:
    perception = ctx.registry.resolve(entry.params.get("perception_model", "det-large-sim"))
    flat = perception.model_copy(deep=True)
    for proto in flat.params.get("prototypes", {}).values():
        proto["expand"] = {}  # the simulated VLM has no metric box knowledge
    labels = classes or list(flat.params.get("prototypes", {}))
    dets = DET_BACKENDS[flat.backend](flat, frames, labels, 0.0)
    tree = compile_rule(rule)
    noise = float(entry.params.get("noise", 0.08))
    out = []
    for f, fd in zip(frames, dets, strict=True):
        st = SceneState(f.t, [SceneObject(d.label, d) for d in fd.dets], fd.width, fd.height)
        yes = bool(evaluate(tree, st))
        rng = np.random.default_rng((ctx.seed * 1_000_003 + f.index * 7919 + zlib.crc32(f.source.encode()) % 10_000) & 0x7FFFFFFF)
        if rng.random() < noise:
            yes = not yes
        conf = float(rng.uniform(0.65, 0.95))
        out.append(conf if yes else 1 - conf)
    return out


# ============================================================================ vlm_captioner


class CaptionParams(BlockParams):
    model: str
    prompt: str = "Describe the main object and how it moves in one short sentence."
    frames_per_window: int = 3


@register_block
class VLMCaptioner(Block):
    type_name = "vlm_captioner"
    description = "Caption each window (a few frames) with a VLM."
    inputs = {"windows": "windows"}
    outputs = {"captions": "captions"}
    Params = CaptionParams

    def run(self, windows: list[Window]) -> dict[str, Any]:
        p: CaptionParams = self.params  # type: ignore[assignment]
        entry = self.ctx.registry.resolve(p.model)
        ok, why = entry.available()
        if not ok:
            raise RuntimeError(f"model {entry.uri} unavailable: {why}")
        caps = []
        if entry.backend == "anthropic":
            from autopipe.llm import ClaudeClient, image_block

            client = ClaudeClient(model=entry.params.get("model", "claude-opus-5-5"), effort="low")

            class Cap(BaseModel):
                caption: str

            for w in windows:
                pick = w.frames[:: max(1, len(w.frames) // p.frames_per_window)][: p.frames_per_window]
                content = [image_block(encode_jpeg(f.image)) for f in pick] + [{"type": "text", "text": p.prompt}]
                caps.append(Caption(w.source, w.start_s, w.end_s,
                                    client.ask_json("You caption short video clips.", content, Cap).caption))
            self.ctx.cost.api_usd += client.usage.usd
        elif entry.backend == "caption_sim":
            caps = [Caption(w.source, w.start_s, w.end_s, _sim_caption(w)) for w in windows]
            self.ctx.cost.api_usd += entry.usd_per_call * len(windows)
        else:
            raise ValueError(f"unknown captioner backend {entry.backend}")
        self.ctx.cost.charge(entry.uri, len(windows), 0.0, entry.latency_on(self.ctx.deploy_target))
        return {"captions": caps}


HUE_NAMES = [(10, "red"), (35, "yellow"), (85, "green"), (130, "blue"), (160, "purple"), (180, "red")]


def salient_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    return (hsv[..., 1] > 100) & (hsv[..., 2] > 60)


def _sim_caption(w: Window) -> str:
    cents, hues, fills = [], [], []
    for f in w.frames:
        m = salient_mask(f.image)
        if m.sum() < 30:
            continue
        ys, xs = np.nonzero(m)
        cents.append((xs.mean(), ys.mean()))
        hues.append(np.median(cv2.cvtColor(f.image, cv2.COLOR_BGR2HSV)[..., 0][m]))
        fills.append(m.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)))
    if not cents:
        return "an empty scene"
    hue = float(np.median(hues))
    color = next(name for lim, name in HUE_NAMES if hue <= lim)
    shape = "ball" if np.median(fills) < 0.9 else "box"
    dx, dy = cents[-1][0] - cents[0][0], cents[-1][1] - cents[0][1]
    motion = ("right" if dx > 0 else "left") if abs(dx) >= abs(dy) else ("down" if dy > 0 else "up")
    return f"a {color} {shape} moving {motion}"


# ============================================================================ asr


class ASRParams(BlockParams):
    model: str


@register_block
class ASR(Block):
    type_name = "asr"
    description = "Speech to text with speaker labels (sidecar captions, or Whisper when installed)."
    inputs = {"audio": "audio"}
    outputs = {"transcript": "transcript"}
    Params = ASRParams

    def run(self, audio: AudioData) -> dict[str, Any]:
        p: ASRParams = self.params  # type: ignore[assignment]
        entry = self.ctx.registry.resolve(p.model)
        ok, why = entry.available()
        if not ok:
            raise RuntimeError(f"model {entry.uri} unavailable: {why}")
        if entry.backend == "sidecar_vtt":
            src = Path(audio.source)
            vtt = src.with_name(src.stem + ".vtt")
            if not vtt.exists():
                raise RuntimeError(f"no caption sidecar {vtt}")
            segs = parse_vtt(vtt.read_text())
        elif entry.backend == "faster_whisper":
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]

            model = WhisperModel(entry.params.get("size", "small"))
            segments, _ = model.transcribe(audio.path)
            segs = [TranscriptSegment(s.start, s.end, "unknown", s.text.strip()) for s in segments]
        else:
            raise ValueError(f"unknown asr backend {entry.backend}")
        self.ctx.cost.charge(entry.uri, 1, entry.usd_per_call,
                             entry.latency_on(self.ctx.deploy_target) * max(1.0, audio.duration_s / 60), gpu=entry.gpu)
        return {"transcript": segs}


_TS = r"(\d+):(\d+):(\d+(?:\.\d+)?)"


def _secs(m: tuple[Any, ...]) -> float:
    return int(m[0]) * 3600 + int(m[1]) * 60 + float(m[2])


def parse_vtt(text: str) -> list[TranscriptSegment]:
    segs = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = re.match(_TS + r"\s*-->\s*" + _TS, lines[i].strip())
        if m:
            g = m.groups()
            start, end = _secs(g[:3]), _secs(g[3:])
            body = []
            i += 1
            while i < len(lines) and lines[i].strip():
                body.append(lines[i].strip())
                i += 1
            raw = " ".join(body)
            sm = re.match(r"<v\s+([^>]+)>(.*)", raw)
            speaker, txt = (sm.group(1).strip(), sm.group(2)) if sm else ("unknown", raw)
            segs.append(TranscriptSegment(start, end, speaker, re.sub(r"</?v[^>]*>", "", txt).strip()))
        i += 1
    return segs


# ============================================================================ llm_extractor


class ExtractorParams(BlockParams):
    model: str
    instruction: str = "List every action item (a commitment or a request to do something), with who said it."
    # pattern backend: one item per sentence, per turn, or per block of consecutive turns by one speaker
    granularity: Literal["sentence", "turn", "speaker_block"] = "sentence"


class _Items(BaseModel):
    items: list[ExtractedItem]


COMMIT = re.compile(
    r"\b(i will|i'll|i am going to|i'm going to|can you|could you|please|action item|let's make sure|"
    r"we need to|you need to|make sure to)\b",
    re.I,
)


@register_block
class LLMExtractor(Block):
    type_name = "llm_extractor"
    description = "Extract structured items (e.g. action items) from a transcript with an LLM or patterns."
    inputs = {"transcript": "transcript"}
    outputs = {"items": "items"}
    Params = ExtractorParams

    def run(self, transcript: list[TranscriptSegment]) -> dict[str, Any]:
        p: ExtractorParams = self.params  # type: ignore[assignment]
        entry = self.ctx.registry.resolve(p.model)
        ok, why = entry.available()
        if not ok:
            raise RuntimeError(f"model {entry.uri} unavailable: {why}")
        if entry.backend == "patterns":
            items = []
            if p.granularity == "speaker_block":
                merged: list[TranscriptSegment] = []
                for s in transcript:
                    if merged and merged[-1].speaker == s.speaker:
                        merged[-1] = TranscriptSegment(merged[-1].start_s, s.end_s, s.speaker,
                                                       merged[-1].text + " " + s.text)
                    else:
                        merged.append(s)
                transcript = merged
            for s in transcript:
                if p.granularity in ("turn", "speaker_block"):
                    if COMMIT.search(s.text):
                        items.append(ExtractedItem(text=s.text.strip(), speaker=s.speaker, time_s=s.start_s))
                    continue
                for sent in re.split(r"(?<=[.!?])\s+", s.text):
                    if COMMIT.search(sent):
                        items.append(ExtractedItem(text=sent.strip(), speaker=s.speaker, time_s=s.start_s))
        elif entry.backend == "anthropic":
            from autopipe.llm import ClaudeClient

            client = ClaudeClient(model=entry.params.get("model", "claude-opus-5-5"),
                                  effort=entry.params.get("effort", "medium"))
            text = "\n".join(f"[{s.start_s:.1f}s] {s.speaker}: {s.text}" for s in transcript)
            items = client.ask_json(
                "You extract structured items from meeting transcripts. Use the timestamp of the line where the "
                "item is stated and the name of the speaker who stated it. Keep each item's text short.",
                [{"type": "text", "text": f"{p.instruction}\n\nTranscript:\n{text}"}], _Items).items
            self.ctx.cost.api_usd += client.usage.usd
        else:
            raise ValueError(f"unknown extractor backend {entry.backend}")
        self.ctx.cost.charge(entry.uri, 1, 0.0 if entry.backend == "anthropic" else entry.usd_per_call,
                             entry.latency_on(self.ctx.deploy_target))
        return {"items": items}
