"""Training blocks: auto_labeler, finetune_detector (SPEC section 6, "Training").

These are not DAG nodes: they run as jobs (through JobBackend) and produce registry entries
that pipelines then reference with ``registry://<name>@<version>``.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from autopipe.blocks.backends.detectors import BACKENDS, hue_proposals, proposal_features, weights_path
from autopipe.evals.versioning import EvalSet, assert_no_overlap, media_content_hash
from autopipe.media import iter_frames, video_info
from autopipe.pipelines.types import Detection, Frame
from autopipe.registry import ModelEntry, ModelRegistry


@dataclass
class AutoLabelResult:
    path: Path
    n_frames: int
    n_boxes: int
    media_hashes: list[str]
    gpu_seconds: float
    api_usd: float


def auto_label(media: Iterable[str | Path], teacher_uri: str, classes: list[str], out_path: str | Path,
               registry: ModelRegistry, fps: float = 3.0, deploy_target: str = "gpu_t4",
               exclude: EvalSet | None = None) -> AutoLabelResult:
    """Label frames of `media` with a strong teacher detector. Writes JSONL (one line per frame)."""
    teacher = registry.resolve(teacher_uri)
    fn = BACKENDS[teacher.backend]
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    hashes, n_frames, n_boxes = [], 0, 0
    with out_path.open("w") as fh:
        for m in media:
            h = media_content_hash(m)
            if exclude is not None:
                assert_no_overlap([h], exclude)  # eval media in a training pool is a bug: fail loudly
            hashes.append(h)
            info = video_info(m)
            step = 1 if info.is_image else max(1, int(round(info.fps / fps)))
            frames = [Frame(t, i, img, str(m)) for i, t, img in iter_frames(m, every_n=step)]
            for fd in fn(teacher, frames, classes, 0.3):
                fh.write(json.dumps({"media": str(m), "media_hash": h, "t": fd.t, "index": fd.index,
                                     "boxes": [{"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "label": d.label,
                                                "score": d.score} for d in fd.dets]}) + "\n")
                n_frames += 1
                n_boxes += len(fd.dets)
    lat = teacher.latency_on(deploy_target) * n_frames
    return AutoLabelResult(out_path, n_frames, n_boxes, hashes, lat if teacher.gpu else 0.0,
                           teacher.usd_per_call * n_frames)


def _iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _softmax_regression(X: np.ndarray, y: np.ndarray, n_cls: int, l2: float = 1e-3, iters: int = 600,
                        lr: float = 0.5, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    W = rng.normal(0, 0.01, (X.shape[1], n_cls))
    b = np.zeros(n_cls)
    counts = np.bincount(y, minlength=n_cls).astype(float)
    cw = (len(y) / (n_cls * np.maximum(counts, 1)))[y]  # class-balanced weights
    Y = np.eye(n_cls)[y]
    for _ in range(iters):
        z = X @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) * cw[:, None] / len(y)
        W -= lr * (X.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return W, b


def finetune_detector(labels_path: str | Path, classes: list[str], out_dir: str | Path, registry: ModelRegistry,
                      name: str, eval_set: EvalSet | None, teacher_uri: str, seed: int = 0,
                      iou_pos: float = 0.3) -> ModelEntry:
    """Fine-tune a small detector head (proposals + softmax classifier + box offsets) on auto-labels.

    Refuses to train if any training media overlaps the frozen eval set.
    """
    rows = [json.loads(line) for line in Path(labels_path).read_text().splitlines() if line.strip()]
    train_hashes = sorted({r["media_hash"] for r in rows})
    if eval_set is not None:
        assert_no_overlap(train_hashes, eval_set)
    cls_list = ["__background__", *classes]
    feats: list[np.ndarray] = []
    ys: list[int] = []
    regs: dict[int, list[Any]] = {c: [] for c in range(1, len(cls_list))}
    by_media: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_media.setdefault(r["media"], []).append(r)
    for media, frs in by_media.items():
        info = video_info(media)
        want = {r["index"]: r for r in frs}
        step = 1 if info.is_image else max(1, min(want) if len(want) == 1 else int(np.median(np.diff(sorted(want)))))
        for idx, _t, img in iter_frames(media, every_n=step):
            r = want.get(idx)
            if r is None:
                continue
            gts = [((b["x1"], b["y1"], b["x2"], b["y2"]), b["label"]) for b in r["boxes"] if b["label"] in classes]
            for x, y, bw, bh, _ in hue_proposals(img):
                pb = (x, y, x + bw, y + bh)
                best, lab, gbox = 0.0, 0, None
                for g, gl in gts:
                    # a proposal is a positive if it lies mostly inside a teacher box
                    ix = max(0.0, min(pb[2], g[2]) - max(pb[0], g[0])) * max(0.0, min(pb[3], g[3]) - max(pb[1], g[1]))
                    cover = ix / max(1.0, bw * bh)
                    s = max(_iou(pb, g), cover if cover > 0.8 else 0.0)
                    if s > best:
                        best, lab, gbox = s, cls_list.index(gl), g
                k = lab if best >= iou_pos else 0
                feats.append(proposal_features(img, (x, y, bw, bh)))
                ys.append(k)
                if k and gbox is not None:
                    regs[k].append(((gbox[0] - pb[0]) / bw, (gbox[1] - pb[1]) / bh, (gbox[2] - pb[2]) / bw,
                                    (gbox[3] - pb[3]) / bh))
    if not feats:
        raise RuntimeError("no training proposals found; check auto-labels")
    X = np.stack(feats)
    y_arr = np.asarray(ys)
    mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-6
    W, b = _softmax_regression((X - mu) / sd, y_arr, len(cls_list), seed=seed)
    box_reg = np.zeros((len(cls_list), 4))
    for k, rs in regs.items():
        if rs:
            box_reg[k] = np.median(np.asarray(rs), axis=0)
    pred = ((X - mu) / sd @ W + b).argmax(axis=1)
    train_acc = float((pred == y_arr).mean())
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    version = registry.next_version(name)
    wpath = out_dir / f"{name}-{version}.npz"
    np.savez(wpath, W=W, b=b, mu=mu, sd=sd, classes=np.array(cls_list), box_reg=box_reg)
    teacher = registry.resolve(teacher_uri)
    entry = ModelEntry(
        name=name, version=version, task="detector", backend="blob_head", tier="standard",
        simulated=teacher.simulated,
        description=f"Small detector head fine-tuned on {len(rows)} auto-labelled frames from {teacher.uri}",
        classes=classes, weights_uri=weights_path(wpath), parent=teacher.uri, train_data_hashes=train_hashes,
        latency_s_per_call={"cpu": 0.02, "gpu_t4": 0.01, "gpu_a10": 0.006, "edge_jetson": 0.03}, gpu=True,
        metrics={"train_accuracy": round(train_acc, 4), "n_proposals": int(len(y_arr)),
                 "n_positive": int((y_arr > 0).sum()), "n_frames": len(rows)},
    )
    registry.register(entry)
    return entry


def detection_to_dict(d: Detection) -> dict[str, Any]:
    return {"x1": d.x1, "y1": d.y1, "x2": d.x2, "y2": d.y2, "label": d.label, "score": d.score}
