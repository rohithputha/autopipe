"""Embeddings & retrieval: video_clip_embedder, text_embedder, vector_index, image_embedder."""

from __future__ import annotations

import re
import zlib
from typing import Any

import cv2
import numpy as np

from autopipe.blocks.base import Block, BlockParams, register_block
from autopipe.blocks.reasoning import salient_mask
from autopipe.contracts.outputs import RetrievalResult
from autopipe.pipelines.types import Caption, Embeddings, Frame, Window

COLOR_WORDS = {"red": 0, "yellow": 1, "green": 2, "blue": 3, "purple": 4}
MOTION_WORDS = {"left": 0, "right": 1, "up": 2, "down": 3}
SHAPE_WORDS = {"ball": 0, "circle": 0, "sphere": 0, "box": 1, "square": 1, "cube": 1}
CM_DIM = len(set(COLOR_WORDS.values())) + 4 + 2


def _hue_bucket(h: float) -> int:
    if h <= 10 or h > 160:
        return 0
    if h <= 35:
        return 1
    if h <= 85:
        return 2
    if h <= 130:
        return 3
    return 4


def colormotion_vector(frames: list[Frame]) -> np.ndarray:
    v = np.zeros(CM_DIM, np.float32)
    cents, fills = [], []
    for f in frames:
        m = salient_mask(f.image)
        if m.sum() < 30:
            continue
        hsv = cv2.cvtColor(f.image, cv2.COLOR_BGR2HSV)
        for h in hsv[..., 0][m][::7]:
            v[_hue_bucket(float(h))] += 1
        ys, xs = np.nonzero(m)
        cents.append((xs.mean(), ys.mean()))
        fills.append(m.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1)))
    if v[:5].sum():
        v[:5] /= v[:5].sum()
    if len(cents) >= 2:
        dx, dy = cents[-1][0] - cents[0][0], cents[-1][1] - cents[0][1]
        n = max(1e-6, abs(dx) + abs(dy))
        v[5 + (1 if dx > 0 else 0)] = abs(dx) / n
        v[7 + (1 if dy > 0 else 0)] = abs(dy) / n
    if fills:
        v[9 + (0 if np.median(fills) < 0.9 else 1)] = 0.5
    return v / max(1e-6, float(np.linalg.norm(v)))


def keyword_vector(text: str) -> np.ndarray:
    v = np.zeros(CM_DIM, np.float32)
    words = re.findall(r"[a-z]+", text.lower())
    for w in words:
        if w in COLOR_WORDS:
            v[COLOR_WORDS[w]] = 1.0
        if w in MOTION_WORDS:
            v[5 + MOTION_WORDS[w]] = 1.0
        if w in SHAPE_WORDS:
            v[9 + SHAPE_WORDS[w]] = 0.5
    return v / max(1e-6, float(np.linalg.norm(v)))


BOW_DIM = 512
STOP = {"a", "an", "the", "of", "is", "and", "to", "in", "on", "that", "with", "moving", "clip", "where", "shows"}


def bow_vector(text: str) -> np.ndarray:
    v = np.zeros(BOW_DIM, np.float32)
    for w in re.findall(r"[a-z]+", text.lower()):
        if w not in STOP:
            v[zlib.crc32(w.encode()) % BOW_DIM] += 1.0
    return v / max(1e-6, float(np.linalg.norm(v)))


class EmbedParams(BlockParams):
    model: str


@register_block
class VideoClipEmbedder(Block):
    type_name = "video_clip_embedder"
    description = "Embed each window of frames into a vector."
    inputs = {"windows": "windows"}
    outputs = {"embeddings": "embeddings"}
    Params = EmbedParams

    def run(self, windows: list[Window]) -> dict[str, Any]:
        entry = self.ctx.registry.resolve(self.params.model)  # type: ignore[attr-defined]
        if entry.backend != "color_motion":
            raise ValueError(f"unsupported video embedder backend {entry.backend}")
        mat = np.stack([colormotion_vector(w.frames) for w in windows]) if windows else np.zeros((0, CM_DIM))
        meta = [{"item": w.source, "start_s": w.start_s, "end_s": w.end_s} for w in windows]
        self.ctx.cost.charge(entry.uri, len(windows), entry.usd_per_call, entry.latency_on(self.ctx.deploy_target))
        return {"embeddings": Embeddings(mat, meta)}


@register_block
class ImageEmbedder(Block):
    type_name = "image_embedder"
    description = "Embed individual frames (colour/shape descriptor) - one row per frame."
    inputs = {"frames": "frames"}
    outputs = {"embeddings": "embeddings"}
    Params = EmbedParams

    def run(self, frames: list[Frame]) -> dict[str, Any]:
        entry = self.ctx.registry.resolve(self.params.model)  # type: ignore[attr-defined]
        mat = np.stack([colormotion_vector([f]) for f in frames]) if frames else np.zeros((0, CM_DIM))
        meta = [{"item": f.source, "start_s": f.t, "end_s": f.t} for f in frames]
        self.ctx.cost.charge(entry.uri, len(frames), entry.usd_per_call, entry.latency_on(self.ctx.deploy_target))
        return {"embeddings": Embeddings(mat, meta)}


@register_block
class TextEmbedder(Block):
    type_name = "text_embedder"
    description = "Embed text queries (or captions, via caption_embedder) into vectors."
    inputs = {"queries": "queries"}
    outputs = {"query_embeddings": "query_embeddings"}
    Params = EmbedParams

    def run(self, queries: list[str]) -> dict[str, Any]:
        entry = self.ctx.registry.resolve(self.params.model)  # type: ignore[attr-defined]
        fn = {"keyword_proj": keyword_vector, "bag_of_words": bow_vector}[entry.backend]
        mat = np.stack([fn(q) for q in queries]) if queries else np.zeros((0, 1))
        self.ctx.cost.charge(entry.uri, len(queries), entry.usd_per_call, entry.latency_on(self.ctx.deploy_target))
        return {"query_embeddings": Embeddings(mat, [{"query": q} for q in queries])}


@register_block
class CaptionEmbedder(Block):
    type_name = "caption_embedder"
    description = "Embed window captions with a text embedder so they can be searched like clips."
    inputs = {"captions": "captions"}
    outputs = {"embeddings": "embeddings"}
    Params = EmbedParams

    def run(self, captions: list[Caption]) -> dict[str, Any]:
        entry = self.ctx.registry.resolve(self.params.model)  # type: ignore[attr-defined]
        fn = {"keyword_proj": keyword_vector, "bag_of_words": bow_vector}[entry.backend]
        mat = np.stack([fn(c.text) for c in captions]) if captions else np.zeros((0, 1))
        meta = [{"item": c.source, "start_s": c.start_s, "end_s": c.end_s, "caption": c.text} for c in captions]
        return {"embeddings": Embeddings(mat, meta)}


class IndexParams(BlockParams):
    k: int = 5


@register_block
class VectorIndex(Block):
    type_name = "vector_index"
    description = "Exact cosine-similarity index; returns top-k windows per query."
    inputs = {"embeddings": "embeddings", "query_embeddings": "query_embeddings"}
    outputs = {"retrieval": "retrieval"}
    Params = IndexParams

    def run(self, embeddings: Embeddings, query_embeddings: Embeddings) -> dict[str, Any]:
        k = self.params.k  # type: ignore[attr-defined]
        res = []
        if embeddings.matrix.shape[1] != query_embeddings.matrix.shape[1] and len(query_embeddings.meta):
            raise ValueError(f"embedding dims differ: clips {embeddings.matrix.shape[1]} vs queries "
                             f"{query_embeddings.matrix.shape[1]} (use matching embedders)")
        for qi, qm in enumerate(query_embeddings.meta):
            sims = embeddings.matrix @ query_embeddings.matrix[qi] if len(embeddings.meta) else np.zeros(0)
            order = np.argsort(-sims, kind="stable")[:k]
            hits = [{**embeddings.meta[i], "score": round(float(sims[i]), 4)} for i in order]
            res.append(RetrievalResult(query=qm["query"], hits=hits))
        return {"retrieval": res}
