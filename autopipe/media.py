"""Small media helpers built on ffmpeg/ffprobe and OpenCV.

Images are treated as one-frame videos (SPEC principle 6).
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}


def media_kind(path: str | Path) -> str:
    ext = Path(path).suffix.lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    return "other"


def file_hash(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


@dataclass
class VideoInfo:
    path: str
    fps: float
    n_frames: int
    width: int
    height: int
    duration_s: float
    has_audio: bool = False
    is_image: bool = False


def probe(path: str | Path) -> dict:
    """Return ffprobe JSON (streams + format). Raises RuntimeError on corrupt files."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe not found on PATH")
    proc = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(path)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr.strip()[:300]}")
    return json.loads(proc.stdout)


def video_info(path: str | Path) -> VideoInfo:
    p = str(path)
    if media_kind(p) == "image":
        img = cv2.imread(p)
        if img is None:
            raise RuntimeError(f"cannot read image {p}")
        return VideoInfo(p, 1.0, 1, img.shape[1], img.shape[0], 1.0, False, True)
    cap = cv2.VideoCapture(p)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video {p}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    has_audio = False
    try:
        streams = probe(p).get("streams", [])
        has_audio = any(s.get("codec_type") == "audio" for s in streams)
    except RuntimeError:
        pass
    if fps <= 0 or n <= 0:
        raise RuntimeError(f"video {p} has no decodable frames")
    return VideoInfo(p, float(fps), n, w, h, n / fps, has_audio, False)


def iter_frames(path: str | Path, every_n: int = 1) -> Iterator[tuple[int, float, np.ndarray]]:
    """Yield (frame_index, t_seconds, BGR frame)."""
    info = video_info(path)
    if info.is_image:
        img = cv2.imread(str(path))
        if img is None:
            raise ValueError(f"cannot read image {path}")
        yield 0, 0.0, np.asarray(img)
        return
    cap = cv2.VideoCapture(str(path))
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every_n == 0:
                ok, frame = cap.retrieve()
                if ok:
                    yield i, i / info.fps, frame
            i += 1
    finally:
        cap.release()


def write_video(
    frames: list[np.ndarray] | Iterator[np.ndarray],
    path: str | Path,
    fps: float,
    crf: int = 30,
    audio_wav: str | Path | None = None,
) -> Path:
    """Encode BGR frames to H.264 mp4 via ffmpeg (small files, widely decodable)."""
    frames = list(frames)
    if not frames:
        raise ValueError("no frames")
    h, w = frames[0].shape[:2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
    ]
    if audio_wav:
        cmd += ["-i", str(audio_wav), "-c:a", "aac", "-b:a", "48k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf), "-pix_fmt", "yuv420p", str(path)]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read() if proc.stderr else b""
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg encode failed: {err.decode()[:500]}")
    return path


def cut_clip(src: str | Path, dst: str | Path, start_s: float, end_s: float, pad_s: float = 1.0) -> Path:
    """Cut an evidence clip [start-pad, end+pad] from a video."""
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    s = max(0.0, start_s - pad_s)
    dur = max(0.1, end_s + pad_s - s)
    proc = subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-ss", f"{s:.3f}", "-i", str(src), "-t", f"{dur:.3f}",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "32", "-an", str(dst)],
        capture_output=True,
        timeout=120,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"clip cut failed: {proc.stderr.decode()[:300]}")
    return dst


def encode_jpeg(frame: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return buf.tobytes()
