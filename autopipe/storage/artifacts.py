"""Artifact store. Local filesystem by default; S3/minio when AUTOPIPE_S3_BUCKET is set (needs boto3)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from autopipe.registry import autopipe_home


class ArtifactStore:
    """Interface: put a local file/dir under a key, get it back to a local path."""

    def put(self, local: str | Path, key: str) -> str:  # pragma: no cover - interface
        raise NotImplementedError

    def get(self, uri: str, dest: str | Path) -> Path:  # pragma: no cover - interface
        raise NotImplementedError

    def local_dir(self, key: str) -> Path:
        """A local working directory for `key` (always on local disk)."""
        p = autopipe_home() / "work" / key
        p.mkdir(parents=True, exist_ok=True)
        return p


class LocalArtifactStore(ArtifactStore):
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or autopipe_home() / "artifacts")
        self.root.mkdir(parents=True, exist_ok=True)

    def put(self, local: str | Path, key: str) -> str:
        src, dst = Path(local), self.root / key
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.resolve() != dst.resolve():
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)
        return "file://" + str(dst.resolve())

    def get(self, uri: str, dest: str | Path) -> Path:
        src = Path(uri.removeprefix("file://"))
        dest = Path(dest)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        return dest

    def path(self, key: str) -> Path:
        p = self.root / key
        p.mkdir(parents=True, exist_ok=True)
        return p


class S3ArtifactStore(ArtifactStore):  # pragma: no cover - needs a bucket
    def __init__(self, bucket: str, prefix: str = "autopipe", endpoint_url: str | None = None):
        import boto3  # type: ignore[import-not-found]

        self.s3 = boto3.client("s3", endpoint_url=endpoint_url)
        self.bucket, self.prefix = bucket, prefix

    def put(self, local: str | Path, key: str) -> str:
        src = Path(local)
        files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file()]
        for f in files:
            rel = key if src.is_file() else f"{key}/{f.relative_to(src)}"
            self.s3.upload_file(str(f), self.bucket, f"{self.prefix}/{rel}")
        return f"s3://{self.bucket}/{self.prefix}/{key}"

    def get(self, uri: str, dest: str | Path) -> Path:
        key = uri.removeprefix(f"s3://{self.bucket}/")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(self.bucket, key, str(dest))
        return dest


def default_store() -> ArtifactStore:
    bucket = os.environ.get("AUTOPIPE_S3_BUCKET")
    if bucket:
        return S3ArtifactStore(bucket, endpoint_url=os.environ.get("AUTOPIPE_S3_ENDPOINT"))
    return LocalArtifactStore()
