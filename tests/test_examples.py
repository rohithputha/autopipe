"""Each example's reference pipeline reaches its expected min score on its reference labels (CI check)."""

from __future__ import annotations

import pytest

from autopipe.cli import main

from .conftest import EXAMPLES


@pytest.mark.parametrize("ex", sorted(p.name for p in EXAMPLES.iterdir() if (p / "expected.yaml").exists()))
def test_example_min_score(ex, tmp_path, capsys):
    rc = main(["eval-example", str(EXAMPLES / ex), "--workdir", str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0, out
