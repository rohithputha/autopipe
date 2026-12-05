"""Credential detection for Claude (decision 0016). Only existence is checked; secrets are never read."""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from autopipe.api.app import create_app
from autopipe.auth import auth_status, config_dir
from autopipe.cli import main


def _profile(name: str = "default", active: bool = False) -> None:
    d = config_dir() / "configs"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps({"placeholder": True}))
    if active:
        (config_dir() / "active_config").write_text(name)


def test_not_signed_in():
    st = auth_status()
    assert st["signed_in"] is False and "autopipe login" in st["how"]
    assert main(["whoami"]) == 1


def test_browser_sign_in_profile_is_used():
    _profile()
    st = auth_status()
    assert st == {"signed_in": True, "method": "profile", "profile": "default",
                  "label": 'Claude sign-in (profile "default")'}


def test_active_profile_pointer_and_explicit_profile(monkeypatch):
    _profile("work", active=True)
    assert auth_status()["profile"] == "work"
    _profile("other")
    monkeypatch.setenv("ANTHROPIC_PROFILE", "other")
    assert auth_status()["profile"] == "other"


def test_sdk_precedence_key_beats_profile(monkeypatch):
    _profile()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    st = auth_status()
    assert st["method"] == "api_key" and "sk-test" not in json.dumps(st)


def test_federation_beats_an_implicit_profile(monkeypatch):
    _profile()
    monkeypatch.setenv("ANTHROPIC_FEDERATION_RULE_ID", "r")
    monkeypatch.setenv("ANTHROPIC_ORGANIZATION_ID", "o")
    assert auth_status()["method"] == "federation"


def test_auth_status_endpoint(monkeypatch):
    api = TestClient(create_app())
    r = api.get("/auth/status").json()
    assert r["signed_in"] is False and r["agentic_available"] is False
    _profile()
    monkeypatch.delenv("AUTOPIPE_OFFLINE")
    r = api.get("/auth/status").json()
    assert r["method"] == "profile" and r["agentic_available"] is True
    monkeypatch.setenv("AUTOPIPE_AGENT_PLATFORM", "scripted-demo")
    assert api.get("/auth/status").json()["scripted_demo_agents"] is True


def test_login_without_ant_explains_install(monkeypatch, capsys):
    monkeypatch.setattr("autopipe.auth.shutil.which", lambda _: None)
    assert main(["login"]) == 2
    assert "ant" in capsys.readouterr().err
