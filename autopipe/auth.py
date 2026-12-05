"""How AutoPipe authenticates to Claude (decision 0016).

Preferred: **browser sign-in** with `ant auth login` (a Claude Console account; no API key to create, copy or
store). The Anthropic SDK picks the signed-in profile up by itself, so AutoPipe never handles the token.
Usage is billed to the Console organization. Claude Max, Ultra and Team plans include monthly API credits that
the user can link to that organization on claude.ai (Settings -> Billing); that is how a subscription pays for
AutoPipe's agents. A claude.ai login itself cannot be used: third-party apps may not offer it.

Also supported: `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN` (servers, CI), workload identity federation.

This module only looks at which credential sources exist. It never reads or returns secret values.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

SIGN_IN_COMMAND = "autopipe login"


def config_dir() -> Path:
    if os.environ.get("ANTHROPIC_CONFIG_DIR"):
        return Path(os.environ["ANTHROPIC_CONFIG_DIR"])
    if sys.platform == "win32" and os.environ.get("APPDATA"):
        return Path(os.environ["APPDATA"]) / "Anthropic"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "anthropic"


def _active_profile() -> str:
    if os.environ.get("ANTHROPIC_PROFILE"):
        return os.environ["ANTHROPIC_PROFILE"]
    pointer = config_dir() / "active_config"
    try:
        name = pointer.read_text().strip()
    except OSError:
        name = ""
    return name or "default"


def auth_status() -> dict[str, Any]:
    """Which credential the SDK will use, following its precedence. No secret values."""
    if os.environ.get("ANTHROPIC_API_KEY"):
        return {"signed_in": True, "method": "api_key", "label": "API key (ANTHROPIC_API_KEY)"}
    if os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return {"signed_in": True, "method": "auth_token", "label": "token (ANTHROPIC_AUTH_TOKEN)"}
    profile = _active_profile()
    prof = {"signed_in": True, "method": "profile", "profile": profile,
            "label": f"Claude sign-in (profile \"{profile}\")"}
    has_prof = (config_dir() / "configs" / f"{profile}.json").exists()
    if os.environ.get("ANTHROPIC_PROFILE") and has_prof:  # explicit profile beats federation
        return prof
    if os.environ.get("ANTHROPIC_FEDERATION_RULE_ID") and os.environ.get("ANTHROPIC_ORGANIZATION_ID"):
        return {"signed_in": True, "method": "federation", "label": "workload identity federation"}
    if has_prof:
        return prof
    return {"signed_in": False, "method": "none", "label": "not signed in",
            "how": f"Run `{SIGN_IN_COMMAND}` on the machine that runs AutoPipe (opens a browser), or set "
                   "ANTHROPIC_API_KEY."}


def has_credentials() -> bool:
    return bool(auth_status()["signed_in"])


def _ant() -> str | None:
    return shutil.which("ant")


INSTALL_ANT = """The `ant` CLI is not installed. Install it, then run `autopipe login` again:
  macOS:  brew install anthropics/tap/ant
  other:  see https://platform.claude.com/docs (Anthropic CLI)"""


def login(profile: str | None = None) -> int:
    """Interactive browser sign-in, delegated to `ant auth login`. The user runs this in their own terminal."""
    ant = _ant()
    if not ant:
        print(INSTALL_ANT, file=sys.stderr)
        return 2
    print("Signing in with your Claude Console account in the browser. Usage is billed to the Console "
          "organization you pick (Max, Ultra and Team plans include monthly API credits you can link to it on "
          "claude.ai under Settings -> Billing).\n"
          "If Claude Code on this machine warns that its own login is expiring, run its /login first: "
          "otherwise it may switch to this sign-in and bill that organization.", file=sys.stderr)
    cmd = [ant, "auth", "login"] + (["--profile", profile] if profile else [])
    return subprocess.call(cmd)


def logout() -> int:
    ant = _ant()
    if not ant:
        print(INSTALL_ANT, file=sys.stderr)
        return 2
    return subprocess.call([ant, "auth", "logout"])
