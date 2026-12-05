"""Typed pipeline outputs / labels shared by blocks, metrics and the eval builder."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class TemporalEvent(BaseModel):
    start_s: float
    end_s: float
    label: str
    confidence: float = 1.0
    evidence_clip_uri: str = ""


class BoxLabel(BaseModel):
    """Axis-aligned box in pixel coords (x1, y1, x2, y2)."""

    x1: float
    y1: float
    x2: float
    y2: float
    label: str
    confidence: float = 1.0
    t: float = 0.0


class ClassificationLabel(BaseModel):
    label: str
    confidence: float = 1.0
    time_s: float | None = None  # e.g. robot grasp failure time


class RetrievalResult(BaseModel):
    query: str
    hits: list[dict[str, Any]] = Field(default_factory=list)  # {item, start_s, end_s, score}


class ExtractedItem(BaseModel):
    text: str
    speaker: str = ""
    time_s: float = 0.0


class DataProfile(BaseModel):
    """Output of the Data Profiler (data_profile.json)."""

    n_files: int
    modalities: dict[str, int]
    total_duration_s: float
    files: list[dict[str, Any]]
    corrupt: list[str] = Field(default_factory=list)
    fps_hist: dict[str, int] = Field(default_factory=dict)
    resolution_hist: dict[str, int] = Field(default_factory=dict)
    audio_present: int = 0
    strata: dict[str, list[str]] = Field(default_factory=dict)  # stratum name -> file names
    notes: list[str] = Field(default_factory=list)
