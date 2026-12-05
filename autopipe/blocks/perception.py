"""Perception blocks: detector, tracker, depth_or_homography."""

from __future__ import annotations

import json
from typing import Any, Literal

import cv2
import numpy as np

from autopipe.blocks.backends.detectors import BACKENDS, iou
from autopipe.blocks.base import Block, BlockParams, register_block
from autopipe.pipelines.types import Detection, Frame, FrameDetections, Track, TrackList, VideoData


class DetectorParams(BlockParams):
    model: str
    classes: list[str]
    conf: float = 0.3


@register_block
class Detector(Block):
    type_name = "detector"
    description = "Detect objects of the given classes in each frame using a registry model."
    inputs = {"frames": "frames"}
    outputs = {"boxes": "boxes"}
    Params = DetectorParams

    def run(self, frames: list[Frame]) -> dict[str, Any]:
        p: DetectorParams = self.params  # type: ignore[assignment]
        entry = self.ctx.registry.resolve(p.model)
        if entry.task != "detector":
            raise ValueError(f"{p.model} is a {entry.task} model, not a detector")
        ok, why = entry.available()
        if not ok:
            raise RuntimeError(f"model {entry.uri} unavailable: {why}")
        fn = BACKENDS[entry.backend]
        boxes = fn(entry, frames, p.classes, p.conf)
        self.ctx.cost.charge(entry.uri, len(frames), entry.usd_per_call, entry.latency_on(self.ctx.deploy_target),
                             gpu=entry.gpu)
        return {"boxes": boxes}


class TrackerParams(BlockParams):
    algo: Literal["iou", "bytetrack"] = "bytetrack"
    iou_threshold: float = 0.2
    high_conf: float = 0.5
    max_age_s: float = 1.5
    min_hits: int = 2
    interpolate: bool = True


@register_block
class Tracker(Block):
    type_name = "tracker"
    description = "Associate detections over time into tracks (greedy IoU; 'bytetrack' adds a low-confidence second pass)."
    inputs = {"boxes": "boxes"}
    outputs = {"tracks": "tracks"}
    Params = TrackerParams

    def run(self, boxes: list[FrameDetections]) -> dict[str, Any]:
        p: TrackerParams = self.params  # type: ignore[assignment]
        active: list[Track] = []
        finished: list[Track] = []
        next_id = 1

        def match(tracks: list[Track], dets: list[Detection]) -> tuple[list[tuple[Track, Detection]], list[Detection]]:
            pairs = []
            for tr in tracks:
                last = tr.obs[-1][1]
                for d in dets:
                    if d.label != tr.label:
                        continue
                    s = iou(last, d)
                    # centre-distance fallback for small / fast objects
                    if s < p.iou_threshold:
                        cx = abs((last.x1 + last.x2) - (d.x1 + d.x2)) / 2
                        cy = abs((last.y1 + last.y2) - (d.y1 + d.y2)) / 2
                        size = max(last.x2 - last.x1, last.y2 - last.y1, 1.0)
                        if (cx * cx + cy * cy) ** 0.5 < 0.6 * size:
                            s = p.iou_threshold
                    if s >= p.iou_threshold:
                        pairs.append((s, tr, d))
            pairs.sort(key=lambda x: -x[0])
            used_t, used_d, out = set(), set(), []
            for _, tr, d in pairs:
                if id(tr) in used_t or id(d) in used_d:
                    continue
                used_t.add(id(tr))
                used_d.add(id(d))
                out.append((tr, d))
            return out, [d for d in dets if id(d) not in used_d]

        for fd in boxes:
            dets = list(fd.dets)
            if p.algo == "bytetrack":
                high = [d for d in dets if d.score >= p.high_conf]
                low = [d for d in dets if d.score < p.high_conf]
                m1, rest_high = match(active, high)
                matched_ids = {id(t) for t, _ in m1}
                m2, _ = match([t for t in active if id(t) not in matched_ids], low)
                matched = m1 + m2
                unmatched = rest_high
            else:
                matched, unmatched = match(active, dets)
            for tr, d in matched:
                tr.obs.append((fd.t, d))
            for d in unmatched:
                active.append(Track(next_id, d.label, [(fd.t, d)]))
                next_id += 1
            still = []
            for tr in active:
                if fd.t - tr.obs[-1][0] > p.max_age_s:
                    finished.append(tr)
                else:
                    still.append(tr)
            active = still
        tracks = [t for t in finished + active if len(t.obs) >= p.min_hits]
        if p.interpolate and boxes:
            times = [fd.t for fd in boxes]
            for tr in tracks:
                tr.obs = _interpolate(tr.obs, times)
        tracks.sort(key=lambda t: t.track_id)
        size = (boxes[0].width, boxes[0].height) if boxes else (0, 0)
        return {"tracks": TrackList(tracks, [fd.t for fd in boxes], size)}


def _interpolate(obs: list[tuple[float, Detection]], times: list[float]) -> list[tuple[float, Detection]]:
    """Fill gaps inside a track at the sampled timestamps (short occlusions / missed detections)."""
    if len(obs) < 2:
        return obs
    have = {round(t, 6) for t, _ in obs}
    out = list(obs)
    for (t0, a), (t1, b) in zip(obs, obs[1:], strict=False):
        for t in times:
            if t0 < t < t1 and round(t, 6) not in have:
                w = (t - t0) / (t1 - t0)
                out.append((t, Detection(a.x1 + w * (b.x1 - a.x1), a.y1 + w * (b.y1 - a.y1), a.x2 + w * (b.x2 - a.x2),
                                         a.y2 + w * (b.y2 - a.y2), a.label, min(a.score, b.score) * 0.9)))
    out.sort(key=lambda x: x[0])
    return out


class GeoParams(BlockParams):
    mode: Literal["homography", "depth"] = "homography"
    source: Literal["sidecar", "params"] = "sidecar"
    image_points: list[list[float]] | None = None
    world_points: list[list[float]] | None = None


@register_block
class DepthOrHomography(Block):
    type_name = "depth_or_homography"
    description = ("Ground-plane geometry: image->metres homography from a calibration sidecar (<video>.calib.json) "
                   "or params. Monocular depth mode is planned, not implemented.")
    inputs = {"video": "video"}
    outputs = {"homography": "homography"}
    Params = GeoParams

    def run(self, video: VideoData) -> dict[str, Any]:
        p: GeoParams = self.params  # type: ignore[assignment]
        if p.mode == "depth":
            raise NotImplementedError("depth mode is not implemented in v1; provide a calibration sidecar")
        if p.source == "sidecar":
            path = video.sidecars.get("calib")
            if not path:
                raise RuntimeError(f"no calibration sidecar next to {video.path} (expected <name>.calib.json)")
            cal = json.loads(open(path).read())
            img, world = cal["image_points"], cal["world_points"]
        else:
            if not (p.image_points and p.world_points):
                raise ValueError("image_points and world_points are required when source=params")
            img, world = p.image_points, p.world_points
        Hm = cv2.getPerspectiveTransform(np.array(img, np.float32), np.array(world, np.float32))
        return {"homography": Hm}
