"""Model registry: model choices live in config, not in block code (SPEC section 6).

URIs look like ``registry://<name>@<version>`` (version optional => latest). The built-in
catalogue is ``models.yaml`` next to this file; runs add entries (e.g. fine-tuned detectors)
to a local overlay file under ``$AUTOPIPE_HOME/registry.yaml``.
"""

from __future__ import annotations

import importlib.util
import os
import threading
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

BUILTIN = Path(__file__).with_name("models.yaml")


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    version: str = "v1"
    task: str  # detector | vlm | captioner | embedder_video | embedder_text | asr | extractor | judge
    backend: str
    description: str = ""
    tier: str = "standard"  # weak | standard | strong
    simulated: bool = False  # True => offline simulator / heuristic stand-in, not a real model
    requires: list[str] = Field(default_factory=list)  # python packages or "env:VAR" / "anthropic"
    classes: list[str] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict)
    latency_s_per_call: dict[str, float] = Field(default_factory=dict)  # deploy target -> seconds
    usd_per_call: float = 0.0
    gpu: bool = False
    weights_uri: str | None = None
    parent: str | None = None  # for fine-tunes: registry uri of the base model
    train_data_hashes: list[str] = Field(default_factory=list)  # source media hashes used for training
    metrics: dict[str, Any] = Field(default_factory=dict)

    @property
    def uri(self) -> str:
        return f"registry://{self.name}@{self.version}"

    def latency_on(self, target: str) -> float:
        if target in self.latency_s_per_call:
            return self.latency_s_per_call[target]
        return self.latency_s_per_call.get("cpu", 0.0)

    def available(self) -> tuple[bool, str]:
        for req in self.requires:
            if req.startswith("env:"):
                if not os.environ.get(req[4:]):
                    return False, f"environment variable {req[4:]} not set"
            elif req == "anthropic":
                if importlib.util.find_spec("anthropic") is None:
                    return False, "python package 'anthropic' not installed"
                if not _anthropic_credentials():
                    return False, "no Anthropic credentials (ANTHROPIC_API_KEY / ant auth login)"
            elif importlib.util.find_spec(req) is None:
                return False, f"python package {req!r} not installed"
        return True, ""


def _anthropic_credentials() -> bool:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").exists()


def autopipe_home() -> Path:
    p = Path(os.environ.get("AUTOPIPE_HOME", Path.home() / ".autopipe"))
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_uri(uri: str) -> tuple[str, str | None]:
    s = uri.removeprefix("registry://")
    if "@" in s:
        name, ver = s.split("@", 1)
        return name, ver
    return s, None


def _version_key(v: str) -> tuple[int, str]:
    digits = "".join(ch for ch in v if ch.isdigit())
    return (int(digits) if digits else 0, v)


class ModelRegistry:
    _lock = threading.Lock()

    def __init__(self, entries: list[ModelEntry], overlay_path: Path | None = None):
        self._entries: dict[tuple[str, str], ModelEntry] = {(e.name, e.version): e for e in entries}
        self.overlay_path = overlay_path

    # -- construction -------------------------------------------------------
    @classmethod
    def default(cls) -> ModelRegistry:
        entries = _load_file(BUILTIN)
        for extra in filter(None, os.environ.get("AUTOPIPE_REGISTRY_FILES", "").split(os.pathsep)):
            entries += _load_file(Path(extra))  # e.g. the registry.yaml shipped inside an exported pipeline
        overlay = autopipe_home() / "registry.yaml"
        if overlay.exists():
            entries += _load_file(overlay)
        return cls(entries, overlay)

    # -- queries ------------------------------------------------------------
    def resolve(self, uri: str) -> ModelEntry:
        name, ver = parse_uri(uri)
        if ver is not None:
            try:
                return self._entries[(name, ver)]
            except KeyError:
                raise KeyError(f"model {uri!r} not in registry") from None
        versions = [e for (n, _), e in self._entries.items() if n == name]
        if not versions:
            raise KeyError(f"model {uri!r} not in registry; known: {sorted({n for n, _ in self._entries})}")
        return max(versions, key=lambda e: _version_key(e.version))

    def list(self, task: str | None = None, available_only: bool = False) -> list[ModelEntry]:
        out = [e for e in self._entries.values() if task is None or e.task == task]
        if available_only:
            out = [e for e in out if e.available()[0]]
        return sorted(out, key=lambda e: (e.task, e.name, _version_key(e.version)))

    # -- mutation -----------------------------------------------------------
    def register(self, entry: ModelEntry, persist: bool = True) -> ModelEntry:
        self._entries[(entry.name, entry.version)] = entry
        if persist and self.overlay_path is not None:
            with self._lock:
                existing = _load_file(self.overlay_path) if self.overlay_path.exists() else []
                existing = [e for e in existing if (e.name, e.version) != (entry.name, entry.version)]
                existing.append(entry)
                self.overlay_path.write_text(
                    yaml.safe_dump({"models": [e.model_dump(mode="json") for e in existing]}, sort_keys=False)
                )
        return entry

    def next_version(self, name: str) -> str:
        vs = [_version_key(v)[0] for (n, v) in self._entries if n == name]
        return f"v{(max(vs) + 1) if vs else 1}"


def _load_file(path: Path) -> list[ModelEntry]:
    """Load entries; relative `file://` weight URIs are resolved against the registry file's directory."""
    data = yaml.safe_load(path.read_text()) or {}
    out = []
    for m in data.get("models", []):
        e = ModelEntry.model_validate(m)
        if e.weights_uri and e.weights_uri.startswith("file://") and not e.weights_uri[7:].startswith("/"):
            e.weights_uri = "file://" + str((path.parent / e.weights_uri[7:]).resolve())
        out.append(e)
    return out
