"""Pipeline manifest contract (SPEC.md section 5.4)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

PORT_REF = r"^[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*$"


class BlockSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    inputs: list[str] = Field(default_factory=list)

    @field_validator("inputs")
    @classmethod
    def _refs(cls, v: list[str]) -> list[str]:
        import re

        for ref in v:
            if not re.match(PORT_REF, ref):
                raise ValueError(f"input reference {ref!r} must look like '<block_id>.<port>'")
        return v


class PipelineManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pipeline_id: str = Field(pattern=r"^pl_[A-Za-z0-9_]+$")
    description: str = ""
    blocks: list[BlockSpec]
    outputs: list[str]

    @model_validator(mode="after")
    def _unique_ids(self) -> PipelineManifest:
        ids = [b.id for b in self.blocks]
        dupes = {i for i in ids if ids.count(i) > 1}
        if dupes:
            raise ValueError(f"duplicate block ids: {sorted(dupes)}")
        return self

    @classmethod
    def from_yaml(cls, path: str | Path) -> PipelineManifest:
        return cls.model_validate(yaml.safe_load(Path(path).read_text()))

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False)

    def content_hash(self) -> str:
        """Hash of the pipeline's behaviour-relevant content (not its id/description)."""
        payload = json.dumps(
            {"blocks": [b.model_dump(mode="json") for b in self.blocks], "outputs": self.outputs},
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]
