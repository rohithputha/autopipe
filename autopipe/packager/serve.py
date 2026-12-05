"""HTTP API for an exported pipeline: POST /process, GET /health.

This is the *deployed* inference server, so it runs the pipeline in the request (in FastAPI's
threadpool). The platform API never does this; it goes through JobBackend.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from starlette.datastructures import UploadFile

from autopipe.contracts import PipelineManifest
from autopipe.packager import serialize_outputs
from autopipe.pipelines.runtime import run_pipeline
from autopipe.registry import ModelRegistry


def create_app(pipeline_path: str | Path, deploy_target: str = "cpu") -> FastAPI:
    manifest = PipelineManifest.from_yaml(pipeline_path)
    registry = ModelRegistry.default()
    app = FastAPI(title=f"AutoPipe pipeline {manifest.pipeline_id}")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "pipeline_id": manifest.pipeline_id, "pipeline_hash": manifest.content_hash()}

    @app.post("/process")
    async def process(request: Request) -> dict[str, Any]:
        ctype = request.headers.get("content-type", "")
        with tempfile.TemporaryDirectory() as tmp:
            if ctype.startswith("multipart/form-data"):
                form = await request.form()
                upload = form.get("file")
                if not isinstance(upload, UploadFile) or not upload.filename:
                    raise HTTPException(400, "multipart body needs a `file` field")
                path = Path(tmp) / Path(upload.filename).name
                with path.open("wb") as fh:
                    shutil.copyfileobj(upload.file, fh)
                for side in form.getlist("sidecar"):
                    if isinstance(side, UploadFile) and side.filename:
                        with (Path(tmp) / Path(side.filename).name).open("wb") as fh:
                            shutil.copyfileobj(side.file, fh)
                extra = json.loads(str(form.get("inputs") or "{}"))
            else:
                body = await request.json()
                if "path" not in body:
                    raise HTTPException(400, 'JSON body needs {"path": ...}')
                path = Path(body["path"])
                if not path.exists():
                    raise HTTPException(404, f"{path} not found inside the container")
                extra = body.get("inputs", {})
            from starlette.concurrency import run_in_threadpool

            res = await run_in_threadpool(run_pipeline, manifest, path, registry, deploy_target, 0, tmp, extra)
            return {"pipeline_id": manifest.pipeline_id, **serialize_outputs(res), "cost": res.cost.as_dict()}

    return app
