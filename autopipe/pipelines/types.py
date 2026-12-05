"""Runtime data types flowing between blocks.

Port types are plain strings in block declarations; this module documents them
and provides the Python containers. Keep these boring and serialisable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Port type name -> human description (used by validation errors and blocks/README.md).
PORT_TYPES: dict[str, str] = {
    "media": "path to an input file or directory (the pipeline input)",
    "video": "VideoData: decoded video handle (path, fps, size, duration)",
    "frames": "list[Frame]: sampled frames with timestamps",
    "boxes": "list[FrameDetections]: per-frame detections",
    "tracks": "list[Track]: tracked objects over time",
    "homography": "np.ndarray 3x3 mapping image pixels to ground-plane meters",
    "hits": "Hits: per-timestamp scores, optionally several named channels",
    "events": "list[TemporalEvent]",
    "outcome": "ClassificationLabel (label + optional time)",
    "audio": "AudioData: wav path + sample rate",
    "transcript": "list[TranscriptSegment]",
    "items": "list[ExtractedItem]",
    "windows": "list[Window]: time windows of a video (or corpus) with frames",
    "embeddings": "Embeddings: matrix + per-row metadata",
    "queries": "list[str]: text queries (extra pipeline input)",
    "query_embeddings": "Embeddings for text queries",
    "retrieval": "list[RetrievalResult]",
    "captions": "list[Caption]: text descriptions of windows",
    "shots": "list[tuple[float, float]]: shot boundaries",
}


@dataclass
class VideoData:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int
    duration_s: float
    is_image: bool = False
    sidecars: dict[str, str] = field(default_factory=dict)  # e.g. {"calib": "...json", "vtt": "..."}


@dataclass
class Frame:
    t: float
    index: int
    image: np.ndarray
    source: str = ""


@dataclass
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    score: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def as_list(self) -> list[float]:
        return [self.x1, self.y1, self.x2, self.y2]


@dataclass
class FrameDetections:
    t: float
    index: int
    dets: list[Detection]
    width: int = 0
    height: int = 0


@dataclass
class Track:
    track_id: int
    label: str
    obs: list[tuple[float, Detection]]  # (t, det); may contain interpolated entries

    def at(self, t: float, tol: float) -> Detection | None:
        best = None
        for tt, d in self.obs:
            if abs(tt - t) <= tol and (best is None or abs(tt - t) < abs(best[0] - t)):
                best = (tt, d)
        return best[1] if best else None


class TrackList(list[Track]):
    """List of tracks that also remembers the sampled timeline and frame size."""

    times: list[float]
    size: tuple[int, int]

    def __init__(self, tracks: list[Track], times: list[float], size: tuple[int, int]):
        super().__init__(tracks)
        self.times = times
        self.size = size


@dataclass
class Hits:
    t: list[float]
    channels: dict[str, list[float]]  # channel -> score per t; "main" is the default
    width: int = 0
    height: int = 0

    @property
    def main(self) -> list[float]:
        return self.channels.get("main") or next(iter(self.channels.values()), [])


@dataclass
class AudioData:
    path: str
    sample_rate: int
    duration_s: float
    source: str = ""


@dataclass
class TranscriptSegment:
    start_s: float
    end_s: float
    speaker: str
    text: str


@dataclass
class Window:
    source: str
    start_s: float
    end_s: float
    frames: list[Frame]


@dataclass
class Embeddings:
    matrix: np.ndarray
    meta: list[dict[str, Any]]


@dataclass
class Caption:
    source: str
    start_s: float
    end_s: float
    text: str
