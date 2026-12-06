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
    # never pick up the developer's real Claude sign-in or keys
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "anthropic_config"))
    for v in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_FEDERATION_RULE_ID",
              "ANTHROPIC_ORGANIZATION_ID", "AUTOPIPE_AGENT_PLATFORM", "AUTOPIPE_HERMES_BIN", "AUTOPIPE_HERMES_HOME",
              "AUTOPIPE_HERMES_SANDBOX", "AUTOPIPE_HERMES_IMAGE", "AUTOPIPE_CHATGPT_MODEL", "AUTOPIPE_CHATGPT_MAX_CALLS"):
        monkeypatch.delenv(v, raising=False)
    return home
