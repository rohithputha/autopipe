"""Standalone-executable support: how module runs and host Python are chosen, frozen or not."""

from __future__ import annotations

import sys

import pytest

from autopipe import _frozen
from autopipe.cli import main


def test_module_cmd_and_host_python(monkeypatch, tmp_path):
    assert _frozen.module_cmd("autopipe.runner.job_entry", "d") == [sys.executable, "-m",
                                                                    "autopipe.runner.job_entry", "d"]
    assert _frozen.host_python() == sys.executable
    monkeypatch.setattr(_frozen, "FROZEN", True)
    assert _frozen.module_cmd("m", "a") == [sys.executable, "__run-module", "m", "a"]
    monkeypatch.setenv("AUTOPIPE_PYTHON", "/opt/py/bin/python3")
    assert _frozen.host_python() == "/opt/py/bin/python3"
    monkeypatch.delenv("AUTOPIPE_PYTHON")
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(RuntimeError, match="needs Python 3 on PATH"):
        _frozen.host_python()


def test_run_module_entry(tmp_path, capsys):
    mod = tmp_path / "ap_probe_mod.py"
    mod.write_text("import sys\nprint('ran', sys.argv[1:])\nraise SystemExit(3)\n")
    sys.path.insert(0, str(tmp_path))
    try:
        code = main(["__run-module", "ap_probe_mod", "a", "b"])
    finally:
        sys.path.remove(str(tmp_path))
    assert code == 3 and "ran ['a', 'b']" in capsys.readouterr().out


def test_version_flag(capsys):
    from autopipe import __version__

    with pytest.raises(SystemExit):
        main(["--version"])
    assert capsys.readouterr().out.strip() == f"autopipe {__version__}"
