"""JobBackend interface and its local-process and Docker implementations.

Every long-running piece of work (experiments, auto-labelling, fine-tuning) is a *job*: a directory
holding `job.json`; the job runs `python -m autopipe.runner.job_entry <job_dir>` and writes
`progress.jsonl` (streamed metrics) and `result.json`.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from autopipe._frozen import module_cmd
from autopipe.registry import autopipe_home


class JobSpec(BaseModel):
    job_id: str
    kind: str  # experiment | finetune
    job_dir: str
    config: dict[str, Any]
    gpus: int = 0
    cpus: float = 2.0
    memory_gb: float = 4.0
    timeout_s: float = 3600.0
    read_only_mounts: list[str] = Field(default_factory=list)  # data dirs the job may read
    network: bool = False  # docker backend: allow egress (e.g. installing a candidate's requirements)


class JobStatus(StrEnum):
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    killed = "killed"


@dataclass
class JobHandle:
    job_id: str
    backend: str
    ref: str  # pid or container id
    job_dir: str
    started_at: float = field(default_factory=time.time)
    gpus: int = 0
    killed: bool = False

    def elapsed(self) -> float:
        return time.time() - self.started_at


def read_progress(job_dir: str | Path) -> list[dict[str, Any]]:
    p = Path(job_dir) / "progress.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # partially written line
    return out


def read_result(job_dir: str | Path) -> dict[str, Any] | None:
    p = Path(job_dir) / "result.json"
    return json.loads(p.read_text()) if p.exists() else None


class JobBackend:
    name = "abstract"

    def prepare(self, spec: JobSpec) -> Path:
        d = Path(spec.job_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "job.json").write_text(spec.model_dump_json(indent=2))
        return d

    def submit(self, spec: JobSpec) -> JobHandle:  # pragma: no cover - interface
        raise NotImplementedError

    def poll(self, h: JobHandle) -> JobStatus:  # pragma: no cover - interface
        raise NotImplementedError

    def kill(self, h: JobHandle) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def logs(self, h: JobHandle) -> str:
        p = Path(h.job_dir) / "job.log"
        return p.read_text()[-20000:] if p.exists() else ""


class LocalProcessBackend(JobBackend):
    """Runs jobs as subprocesses of this machine (dev / CI). Isolation: separate process group."""

    name = "local"

    def __init__(self) -> None:
        self._procs: dict[str, subprocess.Popen[bytes]] = {}

    def submit(self, spec: JobSpec) -> JobHandle:
        d = self.prepare(spec)
        log = open(d / "job.log", "wb")
        env = {**os.environ, "AUTOPIPE_HOME": str(autopipe_home()), "PYTHONUNBUFFERED": "1"}
        proc = subprocess.Popen(module_cmd("autopipe.runner.job_entry", str(d)), stdout=log,
                                stderr=subprocess.STDOUT, env=env, start_new_session=True)
        self._procs[spec.job_id] = proc
        return JobHandle(spec.job_id, self.name, str(proc.pid), str(d), gpus=spec.gpus)

    def poll(self, h: JobHandle) -> JobStatus:
        proc = self._procs.get(h.job_id)
        if proc is None:
            return JobStatus.failed
        rc = proc.poll()
        if rc is None:
            return JobStatus.running
        if h.killed:
            return JobStatus.killed
        return JobStatus.succeeded if rc == 0 and read_result(h.job_dir) is not None else JobStatus.failed

    def kill(self, h: JobHandle) -> None:
        h.killed = True
        proc = self._procs.get(h.job_id)
        if proc and proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=5)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


RUNNER_IMAGE = os.environ.get("AUTOPIPE_RUNNER_IMAGE", "autopipe-runner:latest")


class DockerBackend(JobBackend):
    """Runs each job in its own container: no network, CPU/memory limits, read-only data mounts.

    Paths are mounted at the same absolute location inside the container, so job configs
    need no rewriting. GPUs are requested with `--gpus` when AUTOPIPE_DOCKER_GPUS=1.
    """

    name = "docker"

    def __init__(self, image: str = RUNNER_IMAGE):
        if not shutil.which("docker"):
            raise RuntimeError("docker CLI not found")
        self.image = image

    def submit(self, spec: JobSpec) -> JobHandle:
        d = self.prepare(spec)
        home = autopipe_home()
        name = f"autopipe-{spec.job_id}"
        cmd = ["docker", "run", "-d", "--name", name, "--network", "bridge" if spec.network else "none",
               "--cpus", str(spec.cpus), "--memory", f"{spec.memory_gb}g",
               "-e", f"AUTOPIPE_HOME={home}", "-e", "PYTHONUNBUFFERED=1", "-e", "AUTOPIPE_OFFLINE=1",
               "-v", f"{home}:{home}"]
        if not d.resolve().is_relative_to(home.resolve()):
            cmd += ["-v", f"{d.resolve()}:{d.resolve()}"]
        for m in spec.read_only_mounts:
            cmd += ["-v", f"{m}:{m}:ro"]
        if spec.gpus and os.environ.get("AUTOPIPE_DOCKER_GPUS") == "1":
            cmd += ["--gpus", str(spec.gpus)]
        cmd += [self.image, "python", "-m", "autopipe.runner.job_entry", str(d)]
        out = subprocess.run(cmd, capture_output=True, text=True)
        if out.returncode != 0:
            raise RuntimeError(f"docker run failed: {out.stderr.strip()[:500]}")
        return JobHandle(spec.job_id, self.name, out.stdout.strip(), str(d), gpus=spec.gpus)

    def _inspect(self, h: JobHandle) -> dict[str, Any]:
        out = subprocess.run(["docker", "inspect", h.ref], capture_output=True, text=True)
        return json.loads(out.stdout)[0]["State"] if out.returncode == 0 else {}

    def poll(self, h: JobHandle) -> JobStatus:
        st = self._inspect(h)
        if not st:
            return JobStatus.killed if h.killed else JobStatus.failed
        if st.get("Running"):
            return JobStatus.running
        self._save_logs(h)
        self.cleanup(h)
        if h.killed:
            return JobStatus.killed
        return JobStatus.succeeded if st.get("ExitCode") == 0 and read_result(h.job_dir) else JobStatus.failed

    def _save_logs(self, h: JobHandle) -> None:
        out = subprocess.run(["docker", "logs", h.ref], capture_output=True)
        (Path(h.job_dir) / "job.log").write_bytes(out.stdout + out.stderr)

    def kill(self, h: JobHandle) -> None:
        h.killed = True
        subprocess.run(["docker", "kill", h.ref], capture_output=True)
        self._save_logs(h)
        self.cleanup(h)

    def cleanup(self, h: JobHandle) -> None:
        subprocess.run(["docker", "rm", "-f", h.ref], capture_output=True)


def get_backend(name: str) -> JobBackend:
    if name == "local":
        return LocalProcessBackend()
    if name == "docker":
        return DockerBackend()
    raise ValueError(f"unknown job backend {name!r} (local | docker)")
