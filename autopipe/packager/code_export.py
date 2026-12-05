"""Export an agent-written candidate (research_mode=agentic) as a deployable service.

    export/
      candidate/      the scored snapshot: predict.py, requirements.txt, setup.sh, weights, NOTES.md
      serve.py        stdlib HTTP server + batch CLI around predict() (no extra dependencies)
      manifest.json   provenance: run, experiment, session, code hash, eval/data version, hidden-test metrics
      Dockerfile      installs requirements, runs setup.sh at build time; scoring ran without network, so the
                      image needs no network at run time
      README.md
"""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from pathlib import Path

from autopipe.contracts import ExperimentRecord, TaskSpec
from autopipe.research.contract import OUTPUT_FORMATS

SERVE_PY = '''"""Serve predict() over HTTP, or run it on files.

    python serve.py --port 8080                     POST /process?filename=clip.mp4  (body: the file bytes)
                                                    GET  /health
    python serve.py batch in1.mp4 [in2.mp4 ...]     JSON lines on stdout
"""
import importlib.util
import json
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "candidate"))
_spec = importlib.util.spec_from_file_location("candidate_predict", HERE / "candidate" / "predict.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
predict = _mod.predict
MAX_BYTES = 2 * 1024 ** 3


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, {"ok": True})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        u = urlparse(self.path)
        if u.path != "/process":
            return self._send(404, {"error": "not found"})
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0 or n > MAX_BYTES:
            return self._send(400, {"error": "send the file as the request body"})
        q = parse_qs(u.query)
        name = Path(q.get("filename", ["input.bin"])[0]).name
        inputs = json.loads(q.get("inputs", ["{}"])[0])
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / name
            with open(p, "wb") as fh:
                left = n
                while left:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    fh.write(chunk)
                    left -= len(chunk)
            t = time.perf_counter()
            try:
                out = predict(str(p), inputs)
            except Exception as e:
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
        self._send(200, {"output": out, "wall_s": round(time.perf_counter() - t, 4)})


def main(argv):
    if argv and argv[0] == "batch":
        for f in argv[1:]:
            print(json.dumps({"input": f, "output": predict(str(Path(f).resolve()), {})}), flush=True)
        return 0
    port = int(argv[argv.index("--port") + 1]) if "--port" in argv else 8080
    host = argv[argv.index("--host") + 1] if "--host" in argv else "0.0.0.0"
    ThreadingHTTPServer((host, port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
'''

DOCKERFILE = """# Exported AutoPipe candidate: {title} ({candidate})
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY candidate/ /app/candidate/
RUN if [ -f candidate/requirements.txt ]; then pip install --no-cache-dir -r candidate/requirements.txt; fi
RUN if [ -f candidate/setup.sh ]; then cd candidate && bash setup.sh; fi
COPY serve.py manifest.json README.md /app/
ENV PYTHONUNBUFFERED=1
EXPOSE 8080
ENTRYPOINT ["python", "/app/serve.py"]
CMD ["--port", "8080"]
"""


def export_code_candidate(winner: ExperimentRecord, spec: TaskSpec, dest: str | Path) -> Path:
    dest = Path(dest)
    m = winner.metrics_json or {}
    snap = Path(m.get("snapshot_dir") or winner.config_json["candidate_dir"])
    if not (snap / "predict.py").exists():
        raise FileNotFoundError(f"winner snapshot {snap} has no predict.py")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    shutil.copytree(snap, dest / "candidate", ignore=shutil.ignore_patterns(".venv", "__pycache__", "*.pyc", ".git"))
    (dest / "serve.py").write_text(SERVE_PY)
    test_metrics = {k: v for k, v in m.items() if k not in ("dev", "snapshot_dir", "dev_constraint_violations")}
    manifest = {
        "kind": "code", "task_id": spec.task_id, "title": spec.title, "candidate_id": winner.candidate_id,
        "run_id": winner.run_id, "experiment_id": winner.id, "code_hash": winner.code_hash,
        "agent_session_id": winner.config_json.get("session_id"), "submission": winner.config_json.get("submission"),
        "data_version": winner.data_version, "eval_version": winner.eval_version,
        "hidden_test_metrics": test_metrics, "dev_metrics": m.get("dev", {}),
        "output_type": spec.output.type.value, "output_format": OUTPUT_FORMATS[spec.output.type.value],
        "exported_at": datetime.now(UTC).isoformat(),
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    (dest / "Dockerfile").write_text(DOCKERFILE.format(title=spec.title, candidate=winner.candidate_id))
    notes = (snap / "NOTES.md").read_text() if (snap / "NOTES.md").exists() else "(the agent wrote no NOTES.md)"
    (dest / "README.md").write_text(f"""# {spec.title}

Exported by AutoPipe from run `{winner.run_id}`, experiment `{winner.id}` (candidate `{winner.candidate_id}`,
submission {winner.config_json.get("submission")}). The code was written by an Engineer agent and scored by the
platform; the primary metric `{spec.metric.primary}` on the hidden test split was {m.get("primary")}.

## Run
```bash
docker build -t {winner.candidate_id.removeprefix("cand_").replace("_", "-")} .
docker run -p 8080:8080 {winner.candidate_id.removeprefix("cand_").replace("_", "-")}
curl --data-binary @clip.mp4 "localhost:8080/process?filename=clip.mp4"
```
Without docker: install `candidate/requirements.txt`, run `candidate/setup.sh`, then `python serve.py batch file`.

Output format: `{OUTPUT_FORMATS[spec.output.type.value]}`

## Agent notes
{notes}
""")
    return dest
