"""Support for the standalone executable (a PyInstaller build), where `sys.executable` is AutoPipe itself.

In a normal install these helpers return the usual `python -m ...` commands. In the executable they route module
runs back through the executable (`autopipe __run-module MODULE ...`), and code that needs a real Python (agents'
candidates, their virtualenvs) uses the host's Python 3.
"""

from __future__ import annotations

import os
import runpy
import shutil
import sys

FROZEN = bool(getattr(sys, "frozen", False))
RUN_MODULE = "__run-module"


def module_cmd(module: str, *args: str) -> list[str]:
    """The command that runs `python -m module args...` with AutoPipe's own interpreter and packages."""
    if FROZEN:
        return [sys.executable, RUN_MODULE, module, *args]
    return [sys.executable, "-m", module, *args]


def run_module(argv: list[str]) -> int:
    """`autopipe __run-module MODULE args...` (executable only): run MODULE as __main__."""
    if not argv:
        print(f"usage: autopipe {RUN_MODULE} MODULE [ARGS...]", file=sys.stderr)
        return 2
    sys.argv = [argv[0], *argv[1:]]
    try:
        runpy.run_module(argv[0], run_name="__main__", alter_sys=True)
    except SystemExit as e:
        return e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    return 0


def host_python() -> str:
    """A Python 3 interpreter for code AutoPipe runs but did not write (agents' candidates)."""
    if not FROZEN:
        return sys.executable
    explicit = os.environ.get("AUTOPIPE_PYTHON")
    if explicit:
        return explicit
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError("scoring agents' code needs Python 3 on PATH (or set AUTOPIPE_PYTHON to an interpreter)")
