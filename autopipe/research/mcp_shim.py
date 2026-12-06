"""MCP server (stdio) that gives a local harness AutoPipe's own tools: submit_candidate, ask_human, finish, ...

The harness (Hermes) starts this as a subprocess. It holds no logic: tools/list and tools/call are forwarded to
AutoPipe's model proxy, which hands each call to the session's supervisor and returns its answer (scoring a
submission can take many minutes). Standard library only, so it runs under any Python (`python -I mcp_shim.py`).

Environment: AUTOPIPE_TOOLS_URL (the proxy), AUTOPIPE_TOOLS_KEY (the session key).
"""

from __future__ import annotations

import json
import os
import sys
import threading
import urllib.request
from typing import Any

PROTOCOL = "2025-06-18"


def _post(path: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        os.environ["AUTOPIPE_TOOLS_URL"].rstrip("/") + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['AUTOPIPE_TOOLS_KEY']}"})
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - loopback URL set by AutoPipe
        out: dict[str, Any] = json.loads(r.read() or b"{}")
        return out


def handle(msg: dict[str, Any]) -> dict[str, Any] | None:
    mid, method, params = msg.get("id"), msg.get("method", ""), msg.get("params") or {}
    if mid is None:  # a notification
        return None
    try:
        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": params.get("protocolVersion") or PROTOCOL,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": "autopipe", "version": "1"}}
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": _post("/tools/list", {}, 30).get("tools", [])}
        elif method == "tools/call":
            r = _post("/tools/call", {"name": params.get("name"), "arguments": params.get("arguments") or {}},
                      timeout=float(os.environ.get("AUTOPIPE_TOOLS_TIMEOUT_S", "21600")))
            result = {"content": [{"type": "text", "text": str(r.get("text", ""))}],
                      "isError": bool(r.get("is_error"))}
        else:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}
    except Exception as e:  # report, never crash the harness's connection
        if method == "tools/call":
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"error: AutoPipe did not answer: {type(e).__name__}: {e}"}],
                "isError": True}}
        return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}}
    return {"jsonrpc": "2.0", "id": mid, "result": result}


_out_lock = threading.Lock()


def _answer(msg: Any) -> None:
    msgs = msg if isinstance(msg, list) else [msg]
    out = [r for r in (handle(m) for m in msgs if isinstance(m, dict)) if r is not None]
    if out:
        with _out_lock:
            sys.stdout.write(json.dumps(out if isinstance(msg, list) else out[0]) + "\n")
            sys.stdout.flush()


def main() -> None:
    # each request on its own thread: a long tools/call must not block pings or other calls
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        threading.Thread(target=_answer, args=(msg,), daemon=True).start()


if __name__ == "__main__":
    main()
