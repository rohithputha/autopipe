"""Temporal post-processing: temporal_merger, smoother, event_localizer."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from autopipe.blocks.base import Block, BlockParams, register_block
from autopipe.contracts.outputs import ClassificationLabel, TemporalEvent
from autopipe.pipelines.types import Hits


def _dt(ts: list[float]) -> float:
    if len(ts) < 2:
        return 0.5
    return float(np.median(np.diff(ts)))


class MergerParams(BlockParams):
    label: str = "event"
    threshold: float = 0.5
    gap_s: float = 1.0
    min_len_s: float = 0.5
    channel: str = "main"


@register_block
class TemporalMerger(Block):
    type_name = "temporal_merger"
    description = "Turn per-timestamp scores into events: threshold, merge gaps <= gap_s, drop events < min_len_s."
    inputs = {"hits": "hits"}
    outputs = {"events": "events"}
    Params = MergerParams

    def run(self, hits: Hits) -> dict[str, Any]:
        p: MergerParams = self.params  # type: ignore[assignment]
        scores = hits.channels.get(p.channel, hits.main)
        return {"events": merge_events(hits.t, scores, p.label, p.threshold, p.gap_s, p.min_len_s)}


def merge_events(ts: list[float], scores: list[float], label: str, threshold: float, gap_s: float,
                 min_len_s: float) -> list[TemporalEvent]:
    dt = _dt(ts)
    spans: list[list[Any]] = []  # [start, end, [scores]]
    for t, s in zip(ts, scores, strict=True):
        if s < threshold:
            continue
        if spans and t - spans[-1][1] <= gap_s + 1e-9:
            spans[-1][1] = t
            spans[-1][2].append(s)
        else:
            spans.append([t, t, [s]])
    out = []
    for s0, s1, sc in spans:
        end = s1 + dt
        if end - s0 >= min_len_s:
            out.append(TemporalEvent(start_s=round(s0, 3), end_s=round(end, 3), label=label,
                                     confidence=round(float(np.mean(sc)), 4)))
    return out


class SmootherParams(BlockParams):
    method: Literal["median", "mean", "majority"] = "median"
    window: int = 3


@register_block
class Smoother(Block):
    type_name = "smoother"
    description = "Smooth score channels over time with a median / mean / majority window."
    inputs = {"hits": "hits"}
    outputs = {"hits": "hits"}
    Params = SmootherParams

    def run(self, hits: Hits) -> dict[str, Any]:
        p: SmootherParams = self.params  # type: ignore[assignment]
        k = max(1, p.window)
        out = {}
        for name, vals in hits.channels.items():
            a = np.asarray(vals, dtype=float)
            sm = np.empty_like(a)
            for i in range(len(a)):
                win = a[max(0, i - k // 2): i + k // 2 + 1]
                if p.method == "median":
                    sm[i] = np.median(win)
                elif p.method == "mean":
                    sm[i] = win.mean()
                else:
                    sm[i] = float((win >= 0.5).mean() > 0.5)
            out[name] = sm.tolist()
        return {"hits": Hits(list(hits.t), out, hits.width, hits.height)}


class LocalizerParams(BlockParams):
    mode: Literal["episode_outcome", "first_onset"] = "episode_outcome"
    success_channel: str = "main"
    fallback_channel: str | None = None
    final_window_s: float = 1.0
    success_label: str = "success"
    failure_label: str = "failure"


@register_block
class EventLocalizer(Block):
    type_name = "event_localizer"
    description = ("Localise a single decisive moment. episode_outcome: success if the success channel holds at "
                   "the end; otherwise failure time = last on->off transition of the success channel, or else the last onset of the fallback channel.")
    inputs = {"hits": "hits"}
    outputs = {"outcome": "outcome"}
    Params = LocalizerParams

    def run(self, hits: Hits) -> dict[str, Any]:
        p: LocalizerParams = self.params  # type: ignore[assignment]
        ts = hits.t
        s = np.asarray(hits.channels.get(p.success_channel, hits.main), dtype=float) >= 0.5
        if not ts:
            return {"outcome": ClassificationLabel(label=p.failure_label, confidence=0.0)}
        if p.mode == "first_onset":
            idx = np.flatnonzero(s)
            t = float(ts[idx[0]]) if len(idx) else None
            return {"outcome": ClassificationLabel(label=p.success_label if t is not None else p.failure_label,
                                                   time_s=t)}
        end_t = ts[-1]
        tail = s[[i for i, t in enumerate(ts) if t >= end_t - p.final_window_s]]
        frac = float(tail.mean()) if len(tail) else 0.0
        if frac >= 0.5:
            return {"outcome": ClassificationLabel(label=p.success_label, confidence=round(frac, 3))}
        offs = [ts[i] for i in range(1, len(ts)) if s[i - 1] and not s[i]]
        if offs:
            t_fail: float | None = float(offs[-1])
        elif p.fallback_channel and p.fallback_channel in hits.channels:
            fb = np.asarray(hits.channels[p.fallback_channel]) >= 0.5
            onsets = [ts[i] for i in range(1, len(ts)) if fb[i] and not fb[i - 1]]
            t_fail = float(onsets[-1]) if onsets else None
        else:
            t_fail = None
        return {"outcome": ClassificationLabel(label=p.failure_label, confidence=round(1 - frac, 3), time_s=t_fail)}
