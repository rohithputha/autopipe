"""Ingest / sampling blocks: video_decoder, frame_sampler, audio_extractor, shot_segmenter, clip_windower."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from autopipe.blocks.base import Block, BlockParams, register_block
from autopipe.media import iter_frames, media_kind, video_info
from autopipe.pipelines.types import AudioData, Frame, VideoData, Window

SIDECAR_SUFFIXES = {"calib": ".calib.json", "vtt": ".vtt"}


def decode_video(path: str) -> VideoData:
    info = video_info(path)
    p = Path(path)
    sidecars = {}
    for key, suf in SIDECAR_SUFFIXES.items():
        cand = p.with_name(p.stem + suf)
        if cand.exists():
            sidecars[key] = str(cand)
    return VideoData(path, info.fps, info.n_frames, info.width, info.height, info.duration_s, info.is_image, sidecars)


@register_block
class VideoDecoder(Block):
    type_name = "video_decoder"
    description = "Open a video (or image, as a 1-frame video) and expose its metadata and sidecar files."
    inputs = {"media": "media"}
    outputs = {"video": "video"}

    def run(self, media: str) -> dict[str, Any]:
        return {"video": decode_video(media)}


class SamplerParams(BlockParams):
    mode: Literal["fixed", "scene_change", "motion_gated"] = "fixed"
    fps: float = 2.0
    threshold: float = 12.0  # mean abs diff (0-255) for scene_change / motion_gated
    max_frames: int = 10_000
    resize_width: int | None = None


@register_block
class FrameSampler(Block):
    type_name = "frame_sampler"
    description = "Sample frames at a fixed fps, on scene changes, or only when there is motion."
    inputs = {"video": "video"}
    outputs = {"frames": "frames"}
    Params = SamplerParams

    def run(self, video: VideoData) -> dict[str, Any]:
        p: SamplerParams = self.params  # type: ignore[assignment]
        step = max(1, int(round(video.fps / p.fps))) if not video.is_image else 1
        frames: list[Frame] = []
        prev_small: np.ndarray | None = None
        for idx, t, img in iter_frames(video.path, every_n=1 if p.mode != "fixed" else step):
            if p.resize_width and img.shape[1] != p.resize_width:
                scale = p.resize_width / img.shape[1]
                img = cv2.resize(img, (p.resize_width, int(img.shape[0] * scale)))
            if p.mode == "fixed":
                frames.append(Frame(t, idx, img, video.path))
            else:
                small = cv2.cvtColor(cv2.resize(img, (64, 36)), cv2.COLOR_BGR2GRAY).astype(np.float32)
                keep = prev_small is None
                if prev_small is not None:
                    diff = float(np.mean(np.abs(small - prev_small)))
                    keep = diff >= p.threshold if p.mode == "scene_change" else diff >= p.threshold / 6
                # never sample faster than the requested fps
                if keep and frames and t - frames[-1].t < 1.0 / p.fps - 1e-6:
                    keep = False
                if keep:
                    frames.append(Frame(t, idx, img, video.path))
                    prev_small = small
                elif p.mode == "motion_gated":
                    prev_small = small
            if len(frames) >= p.max_frames:
                break
        return {"frames": frames}


class AudioParams(BlockParams):
    sample_rate: int = 16000


@register_block
class AudioExtractor(Block):
    type_name = "audio_extractor"
    description = "Extract a mono wav track with ffmpeg (keeps sidecar captions reachable)."
    inputs = {"video": "video"}
    outputs = {"audio": "audio"}
    Params = AudioParams

    def run(self, video: VideoData) -> dict[str, Any]:
        p: AudioParams = self.params  # type: ignore[assignment]
        out = Path(self.ctx.workdir) / f"{Path(video.path).stem}.{self.id}.wav"
        out.parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video.path, "-vn", "-ac", "1", "-ar", str(p.sample_rate),
             str(out)],
            capture_output=True,
        )
        if proc.returncode != 0 or not out.exists():
            # no audio stream: return an empty handle; ASR backends that use sidecars still work
            return {"audio": AudioData("", p.sample_rate, video.duration_s, video.path)}
        return {"audio": AudioData(str(out), p.sample_rate, video.duration_s, video.path)}


class ShotParams(BlockParams):
    threshold: float = 25.0
    min_shot_s: float = 0.5


@register_block
class ShotSegmenter(Block):
    type_name = "shot_segmenter"
    description = "Split frames into shots on large colour-histogram changes."
    inputs = {"frames": "frames"}
    outputs = {"shots": "shots"}
    Params = ShotParams

    def run(self, frames: list[Frame]) -> dict[str, Any]:
        p: ShotParams = self.params  # type: ignore[assignment]
        if not frames:
            return {"shots": []}
        bounds = [frames[0].t]
        prev = None
        for f in frames:
            small = cv2.resize(f.image, (32, 18)).astype(np.float32)
            if prev is not None and float(np.mean(np.abs(small - prev))) > p.threshold and f.t - bounds[-1] >= p.min_shot_s:
                bounds.append(f.t)
            prev = small
        end = frames[-1].t + (frames[1].t - frames[0].t if len(frames) > 1 else 1.0)
        shots = [(a, b) for a, b in zip(bounds, bounds[1:] + [end], strict=True)]
        return {"shots": shots}


class WindowParams(BlockParams):
    window_s: float = 2.0
    stride_s: float = 2.0
    fps: float = 4.0
    use_shots: bool = False


@register_block
class ClipWindower(Block):
    type_name = "clip_windower"
    description = "Cut a video, or every video in a corpus directory, into fixed (or shot-aligned) windows."
    inputs = {"media": "media", "shots": "shots"}
    optional_inputs = {"shots"}
    outputs = {"windows": "windows"}
    Params = WindowParams

    def run(self, media: str, shots: list[tuple[float, float]] | None = None) -> dict[str, Any]:
        p: WindowParams = self.params  # type: ignore[assignment]
        src = Path(media)
        videos = sorted(x for x in src.iterdir() if media_kind(x) == "video") if src.is_dir() else [src]
        windows: list[Window] = []
        for v in videos:
            info = video_info(v)
            step = max(1, int(round(info.fps / p.fps)))
            frames = [Frame(t, i, img, str(v)) for i, t, img in iter_frames(v, every_n=step)]
            if p.use_shots and shots and len(videos) == 1:
                spans = shots
            else:
                spans = []
                s = 0.0
                while s < info.duration_s - 1e-6:
                    spans.append((s, min(info.duration_s, s + p.window_s)))
                    s += p.stride_s
            for a, b in spans:
                fr = [f for f in frames if a <= f.t < b]
                if fr:
                    windows.append(Window(v.name, a, b, fr))
        return {"windows": windows}
