"""`autopipe` command line.

Pipeline commands (also used inside exported images):
    autopipe validate FILE...                      validate task_spec / pipeline / candidates YAML
    autopipe run PIPELINE --input FILE [--out F]   run a pipeline on one input, print JSON outputs
    autopipe batch PIPELINE --input-dir D --out F  run on every media file in a folder (JSONL)
    autopipe serve --pipeline PIPELINE             HTTP API: POST /process, GET /health
    autopipe eval PIPELINE --task-spec T --eval tsk_x/eval_v1
    autopipe eval-example examples/forklift_proximity [--pipeline P]

Platform commands:
    autopipe new --description ... --data DIR [--task-spec T] [--labels DIR] [--gate-mode auto] [--drive]
    autopipe drive RUN | status RUN | stop RUN | report RUN | runs
    autopipe gate1 RUN (--accept-all | --decisions FILE) [--force]
    autopipe gate2 RUN (--approve [--experiment EXP] | --reject --note TEXT)
    autopipe worker                                drive runs in the background (job loop)
    autopipe api [--worker]                        platform REST API (FastAPI)
    autopipe build-runner                          build the image for the docker job backend
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


# ---------------------------------------------------------------------- pipeline commands
def cmd_validate(a: argparse.Namespace) -> int:
    from pydantic import ValidationError

    from autopipe.contracts import CandidateList, PipelineManifest, TaskSpec
    from autopipe.pipelines.runtime import PipelineValidationError, validate

    bad = 0
    for f in a.files:
        data = yaml.safe_load(Path(f).read_text())
        try:
            if isinstance(data, dict) and "task_id" in data:
                TaskSpec.model_validate(data)
                kind = "task_spec"
            elif isinstance(data, dict) and "blocks" in data:
                validate(PipelineManifest.model_validate(data))
                kind = "pipeline"
            elif isinstance(data, list) or (isinstance(data, dict) and "candidates" in data):
                CandidateList.model_validate(data if isinstance(data, dict) else {"candidates": data})
                kind = "candidates"
            else:
                raise ValueError("unrecognised file: expected a task spec, pipeline or candidate list")
            print(f"OK    {f} ({kind})")
        except (ValidationError, PipelineValidationError, ValueError) as e:
            bad += 1
            print(f"FAIL  {f}\n{e}", file=sys.stderr)
    return 1 if bad else 0


def _run_one(manifest: Any, path: Path, reg: Any, target: str, extra: dict[str, Any]) -> dict[str, Any]:
    from autopipe.packager import serialize_outputs
    from autopipe.pipelines.runtime import run_pipeline

    res = run_pipeline(manifest, path, registry=reg, deploy_target=target, extra_inputs=extra)
    return {"pipeline_id": manifest.pipeline_id, **serialize_outputs(res), "cost": res.cost.as_dict()}


def cmd_run(a: argparse.Namespace) -> int:
    from autopipe.contracts import PipelineManifest
    from autopipe.registry import ModelRegistry

    m = PipelineManifest.from_yaml(a.pipeline)
    out = _run_one(m, Path(a.input), ModelRegistry.default(), a.deploy_target, json.loads(a.inputs or "{}"))
    text = json.dumps(out, indent=2, default=str)
    if a.out:
        Path(a.out).write_text(text)
    print(text)
    return 0


def cmd_batch(a: argparse.Namespace) -> int:
    from autopipe.contracts import PipelineManifest
    from autopipe.media import media_kind
    from autopipe.registry import ModelRegistry

    m = PipelineManifest.from_yaml(a.pipeline)
    reg = ModelRegistry.default()
    files = sorted(p for p in Path(a.input_dir).iterdir() if media_kind(p) in ("video", "image", "audio"))
    n_err = 0
    with open(a.out, "w") as fh:
        for p in files:
            try:
                rec = {"input": p.name, **_run_one(m, p, reg, a.deploy_target, {})}
            except Exception as e:  # keep going; report per-file errors
                n_err += 1
                rec = {"input": p.name, "error": f"{type(e).__name__}: {e}"}
            fh.write(json.dumps(rec, default=str) + "\n")
            print(f"{p.name}: {'error' if 'error' in rec else 'ok'}", file=sys.stderr)
    print(f"{len(files)} file(s), {n_err} error(s) -> {a.out}", file=sys.stderr)
    return 1 if n_err else 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from autopipe.packager.serve import create_app

    uvicorn.run(create_app(a.pipeline, a.deploy_target), host=a.host, port=a.port)
    return 0


def _eval_report(manifest: Any, es: Any, spec: Any, workdir: str) -> dict[str, Any]:
    from autopipe.evals.harness import evaluate_pipeline
    from autopipe.registry import ModelRegistry

    res = evaluate_pipeline(manifest, es, spec, registry=ModelRegistry.default(), workdir=workdir)
    return {"metrics": res.metrics, "constraint_violations": res.constraint_violations,
            "failure_cases": [{k: c[k] for k in ("item_id", "score")} for c in res.failure_cases(10)]}


def cmd_eval(a: argparse.Namespace) -> int:
    from autopipe.contracts import PipelineManifest, TaskSpec
    from autopipe.evals.versioning import EvalStore
    from autopipe.registry import autopipe_home

    spec = TaskSpec.from_yaml(a.task_spec)
    task_id, ver = a.eval.split("/eval_v")
    es = EvalStore(a.eval_root or autopipe_home() / "evals").load(task_id, int(ver))
    _print(_eval_report(PipelineManifest.from_yaml(a.pipeline), es, spec, a.workdir))
    return 0


def cmd_eval_example(a: argparse.Namespace) -> int:
    from autopipe.contracts import PipelineManifest
    from autopipe.examples_util import load_example, load_expected, reference_eval_set

    spec, ref_pipeline = load_example(a.example)
    manifest = PipelineManifest.from_yaml(a.pipeline) if a.pipeline else ref_pipeline
    if manifest is None:
        print("example has no pipeline.yaml; pass --pipeline", file=sys.stderr)
        return 2
    rep = _eval_report(manifest, reference_eval_set(a.example, spec), spec, a.workdir)
    exp = load_expected(a.example)
    score = rep["metrics"]["primary"]
    rep["expected_min_score"] = exp["min_score"]
    rep["pass"] = score >= exp["min_score"]
    _print(rep)
    return 0 if rep["pass"] else 1


# ---------------------------------------------------------------------- platform commands
def _orch() -> Any:
    from autopipe.orchestrator.engine import Orchestrator

    return Orchestrator()


def cmd_new(a: argparse.Namespace) -> int:
    from autopipe.contracts import RunCreate

    spec = yaml.safe_load(Path(a.task_spec).read_text()) if a.task_spec else None
    o = _orch()
    rid = o.create_run(RunCreate(description=a.description, data_dir=a.data, task_spec=spec, gate_mode=a.gate_mode,
                                 labels_dir=a.labels, max_rounds=a.max_rounds, parallelism=a.parallelism,
                                 backend=a.backend, research_mode=a.research,
                                 agent_budget_usd=a.agent_budget_usd, max_submissions=a.max_submissions,
                                 agent_provider=a.agents, agent_harness=a.harness))
    print(rid)
    if a.drive:
        state = o.drive(rid)
        print(f"{rid}: {state.value}", file=sys.stderr)
    return 0


def cmd_drive(a: argparse.Namespace) -> int:
    print(_orch().drive(a.run).value)
    return 0


def cmd_status(a: argparse.Namespace) -> int:
    from autopipe.agents.experiment_agent.tools import leaderboard

    o = _orch()
    run = o.db.get_run(a.run)
    _print({"id": run["id"], "state": run["state"], "task_id": run.get("task_id"),
            "eval_version": run.get("eval_version"), "usage": run.get("usage_json"),
            "winner": run.get("winner_experiment_id"), "error": (run.get("error") or "")[-500:] or None,
            "leaderboard": [{k: r[k] for k in ("experiment_id", "candidate_id", "status", "primary")}
                            for r in leaderboard(o.db.list_experiments(a.run))],
            "events": [f"{e['kind']}: {e['message']}" for e in o.db.events(a.run)][-15:]})
    return 0


def cmd_runs(a: argparse.Namespace) -> int:
    for r in _orch().db.list_runs():
        print(f"{r['id']}  {r['state']:<16} {r.get('task_id') or '':<32} {(r['description'] or '')[:50]}")
    return 0


def cmd_stop(a: argparse.Namespace) -> int:
    _orch().stop(a.run)
    return 0


def cmd_report(a: argparse.Namespace) -> int:
    p = _orch().write_report(a.run)
    print(p or "no report yet")
    return 0


def cmd_gate1(a: argparse.Namespace) -> int:
    from autopipe.agents.eval_builder.schemas import Gate1Submission, ReviewDecision

    o = _orch()
    if a.decisions:
        sub = Gate1Submission.model_validate_json(Path(a.decisions).read_text())
    else:
        draft = o.load_draft(a.run)
        sub = Gate1Submission(decisions=[ReviewDecision(item_id=i.item_id, action="accept")
                                         for i in draft.items if i.needs_review])
    sub.force = sub.force or a.force
    _print(o.submit_gate1(a.run, sub).model_dump())
    return 0


def cmd_gate2(a: argparse.Namespace) -> int:
    o = _orch()
    o.submit_gate2(a.run, approve=not a.reject, experiment_id=a.experiment, note=a.note or "")
    print(o.db.get_run(a.run)["state"])
    return 0


def worker_loop(poll_s: float = 1.0, once: bool = False) -> None:
    """Drive every run that is not waiting or finished. One process; runs are advanced one phase at a time."""
    from autopipe.contracts import RunState
    from autopipe.orchestrator.engine import WAITING

    o = _orch()
    while True:
        busy = False
        for r in o.db.list_runs(limit=500):
            st = RunState(r["state"])
            if not st.terminal and st not in WAITING:
                busy = True
                o.step(r["id"])
        if once and not busy:
            return
        if not busy:
            time.sleep(poll_s)


def cmd_worker(a: argparse.Namespace) -> int:
    worker_loop(a.poll, once=a.once)
    return 0


def cmd_build_runner(a: argparse.Namespace) -> int:
    from autopipe.packager import build_runner_image

    print(build_runner_image(a.tag))
    return 0


def cmd_login(a: argparse.Namespace) -> int:
    if a.chatgpt:
        from autopipe import chatgpt_auth

        return chatgpt_auth.login(port=a.port, open_browser=not a.no_browser)
    from autopipe.auth import auth_status, login

    rc = login(a.profile)
    if rc == 0:
        print(f"AutoPipe now uses: {auth_status()['label']}")
    return rc


def cmd_logout(a: argparse.Namespace) -> int:
    if a.chatgpt:
        from autopipe import chatgpt_auth

        return chatgpt_auth.logout()
    from autopipe.auth import logout

    return logout()


def cmd_auth_status(a: argparse.Namespace) -> int:
    from autopipe.auth import auth_status
    from autopipe.chatgpt_auth import default_auth

    st = auth_status()
    print("Claude:  " + st["label"] + (f"\n         {st['how']}" if not st["signed_in"] else ""))
    g = default_auth().status()
    print("ChatGPT: " + g["label"] + (f"\n         {g['how']}" if not g["signed_in"] else "")
          + (f"\n         warning: {g['warning']}" if g.get("warning") else ""))
    return 0 if st["signed_in"] or g.get("plan_usage") else 1


def cmd_hermes_setup(a: argparse.Namespace) -> int:
    from autopipe.research import hermes_platform

    rc = hermes_platform.setup(a.bin)
    st = hermes_platform.hermes_status()
    print("Hermes harness: " + ("ready" if st["available"] else st.get("how", "not ready")) + f" ({st['home']})")
    return rc


def cmd_api(a: argparse.Namespace) -> int:
    import uvicorn

    from autopipe.api.app import create_app

    uvicorn.run(create_app(inline_worker=a.worker), host=a.host, port=a.port)
    return 0


# ---------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="autopipe", description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    from autopipe import __version__

    p.add_argument("--version", action="version", version=f"autopipe {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("validate", help="validate YAML contracts")
    s.add_argument("files", nargs="+")
    s.set_defaults(fn=cmd_validate)

    for name, fn in (("run", cmd_run), ("batch", cmd_batch)):
        s = sub.add_parser(name, help=f"{name} a pipeline")
        s.add_argument("pipeline")
        if name == "run":
            s.add_argument("--input", required=True)
            s.add_argument("--inputs", help="JSON with extra inputs, e.g. {\"queries\": [...]}")
            s.add_argument("--out")
        else:
            s.add_argument("--input-dir", required=True)
            s.add_argument("--out", required=True)
        s.add_argument("--deploy-target", default="cpu")
        s.set_defaults(fn=fn)

    s = sub.add_parser("serve", help="serve a pipeline over HTTP")
    s.add_argument("--pipeline", required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--deploy-target", default="cpu")
    s.set_defaults(fn=cmd_serve)

    s = sub.add_parser("eval", help="score a pipeline on a frozen eval set")
    s.add_argument("pipeline")
    s.add_argument("--task-spec", required=True)
    s.add_argument("--eval", required=True, help="tsk_x/eval_v1")
    s.add_argument("--eval-root")
    s.add_argument("--workdir", default=".autopipe-work")
    s.set_defaults(fn=cmd_eval)

    s = sub.add_parser("eval-example", help="score an example's reference pipeline against its labels")
    s.add_argument("example")
    s.add_argument("--pipeline")
    s.add_argument("--workdir", default=".autopipe-work")
    s.set_defaults(fn=cmd_eval_example)

    s = sub.add_parser("new", help="create a run")
    s.add_argument("--description", required=True)
    s.add_argument("--data", required=True)
    s.add_argument("--task-spec")
    s.add_argument("--labels")
    s.add_argument("--gate-mode", default="human", choices=["human", "auto"])
    s.add_argument("--max-rounds", type=int, default=2)
    s.add_argument("--parallelism", type=int, default=2)
    s.add_argument("--backend", default="local", choices=["local", "docker"])
    s.add_argument("--research", default="catalog", choices=["catalog", "agentic"],
                   help="agentic: coding agents research and write the candidates (needs a sign-in)")
    s.add_argument("--agents", default="claude", choices=["claude", "chatgpt"],
                   help="agentic: whose models the agents use: Claude (default) or your ChatGPT plan")
    s.add_argument("--harness", default="default", choices=["default", "managed", "hermes", "loop"],
                   help="agentic: the agent loop: managed (Claude Managed Agents), hermes (Hermes Agent, local; "
                        "needs `autopipe hermes-setup`), loop (built-in, ChatGPT only). default: managed for "
                        "Claude, hermes for ChatGPT when set up, else loop")
    s.add_argument("--agent-budget-usd", type=float, help="hard spend limit per Engineer session")
    s.add_argument("--max-submissions", type=int, default=8, help="per Engineer")
    s.add_argument("--drive", action="store_true", help="advance the run now (until a gate or the end)")
    s.set_defaults(fn=cmd_new)

    for name, fn in (("drive", cmd_drive), ("status", cmd_status), ("stop", cmd_stop), ("report", cmd_report)):
        s = sub.add_parser(name)
        s.add_argument("run")
        s.set_defaults(fn=fn)
    sub.add_parser("runs").set_defaults(fn=cmd_runs)

    s = sub.add_parser("gate1", help="submit Gate 1 review")
    s.add_argument("run")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--accept-all", action="store_true")
    g.add_argument("--decisions", help="JSON file: Gate1Submission")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=cmd_gate1)

    s = sub.add_parser("gate2", help="approve or reject the winner")
    s.add_argument("run")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--approve", action="store_true")
    g.add_argument("--reject", action="store_true")
    s.add_argument("--experiment")
    s.add_argument("--note")
    s.set_defaults(fn=cmd_gate2)

    s = sub.add_parser("worker", help="background worker")
    s.add_argument("--poll", type=float, default=1.0)
    s.add_argument("--once", action="store_true", help="exit when nothing is left to do")
    s.set_defaults(fn=cmd_worker)

    s = sub.add_parser("build-runner", help="build the docker image used by the docker job backend")
    s.add_argument("--tag")
    s.set_defaults(fn=cmd_build_runner)

    s = sub.add_parser("login", help="sign in in the browser: Claude Console account (default) or --chatgpt")
    s.add_argument("--profile", help="Claude profile name, to keep several organizations apart")
    s.add_argument("--chatgpt", action="store_true",
                   help="Continue with ChatGPT: agents use your ChatGPT plan (personal / open-source local use)")
    s.add_argument("--port", type=int, help="ChatGPT: loopback callback port (default 1455)")
    s.add_argument("--no-browser", action="store_true", help="ChatGPT: print the URL instead of opening it")
    s.set_defaults(fn=cmd_login)
    s = sub.add_parser("logout", help="remove a browser sign-in from this machine")
    s.add_argument("--chatgpt", action="store_true", help="sign out of ChatGPT (revokes the token)")
    s.set_defaults(fn=cmd_logout)
    s = sub.add_parser("whoami", help="which Claude / ChatGPT sign-in AutoPipe will use")
    s.set_defaults(fn=cmd_auth_status)

    s = sub.add_parser("hermes-setup", help="prepare AutoPipe's own Hermes Agent home (one-time install)")
    s.add_argument("--bin", help="path to the `hermes` executable (default: AUTOPIPE_HERMES_BIN or PATH)")
    s.set_defaults(fn=cmd_hermes_setup)

    s = sub.add_parser("api", help="platform REST API")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--worker", action="store_true", help="also run the worker loop in a background thread")
    s.set_defaults(fn=cmd_api)
    return p


def main(argv: list[str] | None = None) -> int:
    import logging

    from autopipe._frozen import RUN_MODULE, run_module

    args = sys.argv[1:] if argv is None else argv
    if args[:1] == [RUN_MODULE]:  # the executable running one of its own modules (jobs, the MCP shim)
        return run_module(args[1:])
    a = build_parser().parse_args(args)
    logging.basicConfig(level=logging.INFO if a.verbose else logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    return int(a.fn(a) or 0)


if __name__ == "__main__":
    sys.exit(main())
