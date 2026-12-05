from __future__ import annotations

from pydantic import BaseModel, Field

from autopipe.contracts import Candidate


class ResearchOutput(BaseModel):
    notes_md: str = Field(description="research_notes.md: approaches considered, rationale, expected cost")
    candidates: list[Candidate] = Field(min_length=3, max_length=6)
    mode: str = "offline"
