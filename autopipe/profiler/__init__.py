"""Data Profiler: probe uploads for modality, duration, fps, resolution, audio, corruption and strata."""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from autopipe.contracts.outputs import DataProfile
from autopipe.media import iter_frames, media_kind, video_info


def _brightness(path: Path) -> float | None:
    try:
        vals = [float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()) for _, _, img in iter_frames(path, every_n=30)]
        return float(np.mean(vals)) if vals else None
    except Exception:
        return None


def _source_prefix(name: str) -> str:
    m = re.match(r"([A-Za-z]+\d*)[_\-]", name)
    return m.group(1) if m else "default"


def profile_dir(data_dir: str | Path) -> DataProfile:
    root = Path(data_dir)
    files = sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith("."))
    kinds: Counter[str] = Counter()
    fps_hist: Counter[str] = Counter()
    res_hist: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    corrupt: list[str] = []
    total = 0.0
    audio = 0
    sidecars = [p for p in files if p.suffix in (".json", ".vtt")]
    for p in files:
        k = media_kind(p)
        if k in ("other",):
            continue
        kinds[k] += 1
        if k == "audio":
            rows.append({"file": p.name, "kind": k})
            continue
        try:
            info = video_info(p)
        except Exception as e:
            corrupt.append(f"{p.name}: {e}")
            continue
        bright = _brightness(p)
        light = "unknown" if bright is None else ("dim" if bright < 95 else "bright")
        dur_bucket = "image" if info.is_image else ("short" if info.duration_s < 30 else
                                                    "medium" if info.duration_s < 300 else "long")
        stratum = f"src={_source_prefix(p.name)}|light={light}|len={dur_bucket}"
        rows.append({
            "file": p.name, "kind": "image" if info.is_image else "video", "duration_s": round(info.duration_s, 3),
            "fps": round(info.fps, 2), "width": info.width, "height": info.height, "has_audio": info.has_audio,
            "brightness": None if bright is None else round(bright, 1), "stratum": stratum,
            "sidecars": [s.name for s in sidecars if s.stem.split(".")[0] == p.stem],
        })
        total += 0.0 if info.is_image else info.duration_s
        audio += int(info.has_audio)
        if not info.is_image:
            fps_hist[f"{round(info.fps)}"] += 1
        res_hist[f"{info.width}x{info.height}"] += 1
    strata: dict[str, list[str]] = {}
    for r in rows:
        strata.setdefault(r.get("stratum", "default"), []).append(r["file"])
    notes = []
    if corrupt:
        notes.append(f"{len(corrupt)} file(s) could not be decoded and will be ignored")
    if any(r.get("sidecars") for r in rows):
        notes.append("sidecar files found (calibration / captions); blocks can use them")
    return DataProfile(n_files=len(rows), modalities=dict(kinds), total_duration_s=round(total, 2), files=rows,
                       corrupt=corrupt, fps_hist=dict(fps_hist), resolution_hist=dict(res_hist), audio_present=audio,
                       strata=strata, notes=notes)
