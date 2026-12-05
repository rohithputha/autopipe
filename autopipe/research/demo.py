"""Scripted demo agents for UI development and the Playwright test (AUTOPIPE_AGENT_PLATFORM=scripted-demo).

These are NOT Claude: they are fixed Python scripts that call the same tools a Managed Agents session would, so
the UI, scoring, budgets and steering can be exercised without credentials. Their candidates are deliberately
trivial (empty output, or the most common dev label as a constant). Every agent row is marked platform "scripted"
and the UI says so.
"""

from __future__ import annotations

import json
import os
import time
from collections import Counter
from collections.abc import Generator
from typing import Any

from autopipe.research.platform import Call, Cost, Say, ScriptCtx, ScriptedPlatform

Step = Generator[Call | Say | Cost, str | None, None]


def _wait_s() -> float:
    return float(os.environ.get("AUTOPIPE_DEMO_WAIT_S", "120"))


def researcher(ctx: ScriptCtx) -> Step:
    labels = json.loads((ctx.data_root / "dev_labels.json").read_text())
    yield Say(f"[scripted demo] Read {len(labels)} labelled dev items. Proposing three fixed demo candidates.")
    yield Cost(0.3)
    yield Call("submit_research", {
        "notes_md": "Scripted demo research. No web search was done: these candidates are fixed placeholders that "
                    "exercise the platform, not real approaches.",
        "candidates": [
            {"id": "cand_demo_empty", "family": "baseline", "title": "Empty output",
             "approach": "Return an empty prediction for every input (lower bound).",
             "hypothesis": "Scores the floor of the metric; anything useful must beat it."},
            {"id": "cand_demo_majority", "family": "composition", "title": "Most common dev label",
             "approach": "Return the most frequent dev reference as a constant prediction.",
             "hypothesis": "Beats the empty output wherever the label distribution is skewed."},
            {"id": "cand_demo_steerable", "family": "composition", "title": "Steerable demo engineer",
             "approach": "Same constant predictor, but asks the user a question, waits for steering and runs out "
                         "of budget once, to exercise the human channel.",
             "hypothesis": "Exercises ask_human, messages and budget raises."},
        ]})


def _write(ctx: ScriptCtx, pred: Any, note: str) -> None:
    d = ctx.workspace / "candidate"
    d.mkdir(exist_ok=True)
    (d / "constant.json").write_text(json.dumps(pred))
    (d / "predict.py").write_text(
        "import json\nfrom pathlib import Path\n\n"
        "PRED = json.loads((Path(__file__).parent / 'constant.json').read_text())\n\n\n"
        "def predict(input_path, inputs):\n    return PRED\n")
    (d / "NOTES.md").write_text(f"# Scripted demo candidate\n\n{note}\n")


def _majority(ctx: ScriptCtx) -> Any:
    labels = json.loads((ctx.data_root / "dev_labels.json").read_text())
    refs = [json.dumps(x["reference"], sort_keys=True) for x in labels]
    return json.loads(Counter(refs).most_common(1)[0][0]) if refs else {}


def engineer(ctx: ScriptCtx) -> Step:
    cand = ctx.metadata.get("candidate", "")
    if cand == "cand_demo_empty":
        out_type = json.loads((ctx.data_root / "dev_labels.json").read_text())
        key = next(iter(out_type[0]["reference"]), "events") if out_type else "events"
        _write(ctx, {key: [] if key != "label" else ""}, "Empty output.")
        yield Say("[scripted demo] Submitting the empty baseline.")
        yield Call("submit_candidate", {"path": "candidate", "hypothesis": "Empty output: the metric's floor."})
        yield Call("finish", {"summary": "Baseline submitted."})
        return
    _write(ctx, _majority(ctx), "Constant prediction: the most common dev reference.")
    yield Cost(0.4)
    yield Call("submit_candidate", {"path": "candidate",
                                    "hypothesis": "Most common dev label as a constant prediction."})
    if cand == "cand_demo_steerable":
        ans = yield Call("ask_human", {
            "question": "Should I optimise for recall (fewer misses) or precision (fewer false alarms)?",
            "context": "The constant predictor trades one for the other.", "options": ["recall", "precision"]})
        yield Say(f"[scripted demo] Noted: {ans}")
        t0 = time.time()
        while not ctx.inbox and time.time() - t0 < _wait_s():
            time.sleep(0.2)
        for m in ctx.inbox:
            yield Say(f"[scripted demo] I read your message and will act on it in the next submission: {m}")
        yield Cost(3.0)  # with a session budget under $3.40 this pauses the agent until a human raises it
        yield Say("[scripted demo] Budget raised, submitting a second version.")
        yield Call("submit_candidate", {"path": "candidate",
                                        "hypothesis": "Second version after steering (same constant predictor)."})
    yield Call("finish", {"summary": "Scripted demo engineer done."})


_PLATFORM: ScriptedPlatform | None = None


def demo_platform() -> ScriptedPlatform:
    global _PLATFORM
    if _PLATFORM is None:
        _PLATFORM = ScriptedPlatform({"researcher": researcher, "engineer": engineer})
    return _PLATFORM
