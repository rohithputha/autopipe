"""Detector backends. Selected by the registry entry's `backend` field."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autopipe.pipelines.types import Detection, Frame, FrameDetections
from autopipe.registry import ModelEntry

DetectFn = Callable[[ModelEntry, list[Frame], list[str], float], list[FrameDetections]]
BACKENDS: dict[str, DetectFn] = {}


def backend(name: str) -> Callable[[DetectFn], DetectFn]:
    def deco(fn: DetectFn) -> DetectFn:
        BACKENDS[name] = fn
        return fn

    return deco


def _components(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int, int]]:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a >= min_area:
            out.append((int(x), int(y), int(w), int(h), int(a)))
    return out


def _clip_det(d: Detection, w: int, h: int) -> Detection:
    return Detection(max(0.0, d.x1), max(0.0, d.y1), min(float(w), d.x2), min(float(h), d.y2), d.label, d.score)


# --------------------------------------------------------------------------- color_seg (strong teacher, sim)
def _proto_mask(hsv: np.ndarray, proto: dict[str, Any]) -> np.ndarray:
    hch, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    if proto.get("gray"):
        return (s <= proto.get("s_max", 40)) & (v <= proto.get("v_max", 110))
    ranges = proto.get("hue_ranges") or [proto["hue"]]
    m = np.zeros(hch.shape, bool)
    for lo, hi in ranges:
        m |= (hch >= lo) & (hch <= hi)
    return m & (s >= proto.get("s_min", 80)) & (v >= proto.get("v_min", 40))


@backend("color_seg")
def color_seg(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float) -> list[FrameDetections]:
    protos: dict[str, Any] = entry.params["prototypes"]
    kernel = np.ones((3, 3), np.uint8)
    out = []
    for f in frames:
        h, w = f.image.shape[:2]
        hsv = cv2.cvtColor(f.image, cv2.COLOR_BGR2HSV)
        dets: list[Detection] = []
        for cls in classes:
            proto = protos.get(cls)
            if proto is None:
                continue
            m: np.ndarray = _proto_mask(hsv, proto).astype(np.uint8)
            m = np.asarray(cv2.morphologyEx(m, cv2.MORPH_OPEN, kernel))
            m = np.asarray(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel))
            for x, y, bw, bh, area in _components(m, int(proto.get("min_area", 30))):
                e = proto.get("expand", {})
                d = Detection(x - e.get("left", 0) * bw, y - e.get("top", 0) * bh,
                              x + bw + e.get("right", 0) * bw, y + bh + e.get("bottom", 0) * bh,
                              cls, float(min(0.99, 0.6 + 0.4 * area / (bw * bh))))
                if d.score >= conf:
                    dets.append(_clip_det(d, w, h))
        out.append(FrameDetections(f.t, f.index, dets, w, h))
    return out


# --------------------------------------------------------------------------- motion_fg (weak zero-shot, sim)
@backend("motion_fg")
def motion_fg(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float) -> list[FrameDetections]:
    if not frames:
        return []
    thr = float(entry.params.get("diff_threshold", 28))
    min_area = int(entry.params.get("min_area", 60))
    stack = np.stack([f.image for f in frames[:: max(1, len(frames) // 30)]])
    bg = np.median(stack, axis=0).astype(np.float32)
    tall = [c for c in classes if c in ("person", "pedestrian", "worker", "human")]
    other = [c for c in classes if c not in tall]
    kernel = np.ones((5, 5), np.uint8)
    out = []
    for f in frames:
        h, w = f.image.shape[:2]
        diff = np.abs(f.image.astype(np.float32) - bg).max(axis=2)
        m = (diff > thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        dets = []
        for x, y, bw, bh, _ in _components(m, min_area):
            aspect = bh / max(1, bw)
            if aspect > 1.5 and tall:
                label = tall[0]
            elif other:
                label = other[0]
            else:
                label = classes[0]
            score = 0.55
            if score >= conf:
                dets.append(Detection(x, y, x + bw, y + bh, label, score))
        out.append(FrameDetections(f.t, f.index, dets, w, h))
    return out


# --------------------------------------------------------------------------- blob_head (fine-tuned student)
N_HUE_BINS = 12


def hue_proposals(img: np.ndarray, s_min: int = 70, v_min: int = 35, min_area: int = 25
                  ) -> list[tuple[int, int, int, int, int]]:
    """Class-agnostic proposals: connected components per quantised hue bin of saturated pixels,
    plus dark low-saturation components (e.g. machinery)."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hch, s, v = hsv[..., 0].astype(np.int32), hsv[..., 1], hsv[..., 2]
    sat = (s >= s_min) & (v >= v_min)
    props = []
    bins = (hch * N_HUE_BINS // 180).clip(0, N_HUE_BINS - 1)
    kernel = np.ones((3, 3), np.uint8)
    for b in range(N_HUE_BINS):
        m = (sat & (bins == b)).astype(np.uint8)
        if m.sum() < min_area:
            continue
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel)
        props += _components(m, min_area)
    return props


def proposal_features(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, bw, bh = box
    h, w = img.shape[:2]
    patch = img[y:y + bh, x:x + bw]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    sat = hsv[:, 1] > 60
    hist = np.bincount((hsv[sat, 0].astype(np.int32) * N_HUE_BINS // 180).clip(0, N_HUE_BINS - 1),
                       minlength=N_HUE_BINS).astype(np.float32)
    hist /= max(1.0, float(len(hsv)))
    feats = np.concatenate([
        hist,
        [hsv[:, 1].mean() / 255.0, hsv[:, 2].std() / 128.0, np.log(bh / max(1, bw)), np.log1p(bw * bh) / 10.0,
         (y + bh) / h, sat.mean()],
    ])
    return feats.astype(np.float32)


def load_head(weights_uri: str) -> dict[str, Any]:
    path = weights_uri.removeprefix("file://")
    data = np.load(path, allow_pickle=False)
    return {
        "W": data["W"], "b": data["b"], "mu": data["mu"], "sd": data["sd"],
        "classes": [str(c) for c in data["classes"]], "box_reg": data["box_reg"],
    }


_HEAD_CACHE: dict[str, dict[str, Any]] = {}


@backend("blob_head")
def blob_head(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float) -> list[FrameDetections]:
    if not entry.weights_uri:
        raise RuntimeError(f"{entry.uri} has no weights_uri")
    head = _HEAD_CACHE.get(entry.weights_uri) or load_head(entry.weights_uri)
    _HEAD_CACHE[entry.weights_uri] = head
    hcls: list[str] = head["classes"]  # index 0 is background
    out = []
    for f in frames:
        h, w = f.image.shape[:2]
        props = hue_proposals(f.image)
        dets = []
        if props:
            X = np.stack([proposal_features(f.image, p[:4]) for p in props])
            X = (X - head["mu"]) / head["sd"]
            logits = X @ head["W"] + head["b"]
            logits -= logits.max(axis=1, keepdims=True)
            prob = np.exp(logits)
            prob /= prob.sum(axis=1, keepdims=True)
            for (x, y, bw, bh, _), pr in zip(props, prob, strict=True):
                k = int(pr.argmax())
                if k == 0 or hcls[k] not in classes or pr[k] < conf:
                    continue
                reg = head["box_reg"][k]  # dx1, dy1, dx2, dy2 as fractions of proposal w/h
                d = Detection(x + reg[0] * bw, y + reg[1] * bh, x + bw + reg[2] * bw, y + bh + reg[3] * bh,
                              hcls[k], float(pr[k]))
                dets.append(_clip_det(d, w, h))
        out.append(FrameDetections(f.t, f.index, nms(dets, 0.5), w, h))
    return out


# --------------------------------------------------------------------------- shelf backends (sim)
@backend("shelf_gaps")
def shelf_gaps(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float) -> list[FrameDetections]:
    vmax = float(entry.params.get("dark_v_max", 90))
    min_w = float(entry.params.get("min_width_frac", 0.035))
    out = []
    label = classes[0] if classes else "empty_facing"
    for f in frames:
        h, w = f.image.shape[:2]
        hsv = cv2.cvtColor(f.image, cv2.COLOR_BGR2HSV)
        edge_rows = ((hsv[..., 2] > 140) & (hsv[..., 1] < 110)).mean(axis=1) > 0.8
        edges = []
        y = 0
        while y < h:
            if edge_rows[y]:
                y0 = y
                while y < h and edge_rows[y]:
                    y += 1
                edges.append(y0)
            y += 1
        dets = []
        for ey in edges:
            top = max(0, ey - 80)
            region = hsv[top + 25:ey - 3, :, 2] if ey - 3 > top + 25 else hsv[top:ey, :, 2]
            dark = np.median(region, axis=0) < vmax
            runs, x = [], 0  # (start, end, is_dark)
            while x < w:
                x0 = x
                while x < w and dark[x] == dark[x0]:
                    x += 1
                runs.append((x0, x, bool(dark[x0])))
            products = [b - a for a, b, d in runs if not d and b - a >= min_w * w]
            facing = float(np.median(products)) + 6 if products else None
            for a, b, d in runs:
                if not d or b - a < min_w * w:
                    continue
                if a == 0 and facing:  # outer margin: keep only the last facing-width of the run
                    a = max(a, b - int(facing))
                if b == w and facing:
                    b = min(b, a + int(facing))
                n = max(1, int(round((b - a) / facing))) if facing else 1
                step = (b - a) / n
                for k in range(n):
                    dets.append(Detection(a + k * step + 3, top, a + (k + 1) * step - 3, ey, label, 0.8))
        out.append(FrameDetections(f.t, f.index, dets, w, h))
    return out


@backend("dark_regions")
def dark_regions(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float) -> list[FrameDetections]:
    vmax = float(entry.params.get("dark_v_max", 90))
    min_area = int(entry.params.get("min_area", 400))
    label = classes[0] if classes else "empty"
    out = []
    for f in frames:
        h, w = f.image.shape[:2]
        v = cv2.cvtColor(f.image, cv2.COLOR_BGR2HSV)[..., 2]
        m = (v < vmax).astype(np.uint8)
        dets = [Detection(x, y, x + bw, y + bh, label, 0.5) for x, y, bw, bh, _ in _components(m, min_area)]
        out.append(FrameDetections(f.t, f.index, dets, w, h))
    return out


# --------------------------------------------------------------------------- ultralytics (real, optional)
@backend("ultralytics")
def ultralytics_backend(entry: ModelEntry, frames: list[Frame], classes: list[str], conf: float
                        ) -> list[FrameDetections]:
    from ultralytics import YOLO  # type: ignore[import-not-found]

    weights = entry.weights_uri or entry.params.get("weights", "yolov8n.pt")
    model = YOLO(str(weights).removeprefix("file://"))
    cmap: dict[str, str] = entry.params.get("class_map", {})
    out = []
    for f in frames:
        h, w = f.image.shape[:2]
        res = model.predict(f.image, conf=conf, verbose=False)[0]
        dets = []
        for xyxy, c, s in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist(), strict=True):
            name = cmap.get(res.names[int(c)], res.names[int(c)])
            if name in classes:
                x1, y1, x2, y2 = (float(v) for v in xyxy)
                dets.append(Detection(x1, y1, x2, y2, name, float(s)))
        out.append(FrameDetections(f.t, f.index, dets, w, h))
    return out


# --------------------------------------------------------------------------- utils
def iou(a: Detection, b: Detection) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def nms(dets: list[Detection], thr: float) -> list[Detection]:
    keep: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if all(k.label != d.label or iou(k, d) < thr for k in keep):
            keep.append(d)
    return keep


def weights_path(p: str | Path) -> str:
    return "file://" + str(Path(p).resolve())
