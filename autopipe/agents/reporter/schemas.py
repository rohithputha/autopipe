from __future__ import annotations

from pydantic import BaseModel


class ReportRef(BaseModel):
    path: str
    clips: int = 0
