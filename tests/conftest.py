from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
FIXTURES = ROOT / "fixtures"

# tests never call real LLMs; agents use their offline policies
os.environ.setdefault("AUTOPIPE_OFFLINE", "1")


@pytest.fixture(autouse=True)
def autopipe_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    home = tmp_path / "autopipe_home"
    monkeypatch.setenv("AUTOPIPE_HOME", str(home))
    monkeypatch.setenv("AUTOPIPE_OFFLINE", "1")
    monkeypatch.delenv("AUTOPIPE_DB_URL", raising=False)
    monkeypatch.delenv("AUTOPIPE_REGISTRY_FILES", raising=False)
    return home
