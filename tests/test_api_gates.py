"""M5: a run pauses at Gate 1 and resumes after labels are submitted through the API; Gate 2 approve -> export."""

from __future__ import annotations

import io
import zipfile

import pytest
from fastapi.testclient import TestClient

from autopipe.api.app import create_app
from autopipe.orchestrator.engine import Orchestrator

from .conftest import EXAMPLES


@pytest.fixture
def client_and_orch():
    o = Orchestrator()
    return TestClient(create_app(orchestrator=o)), o


def _create(client, ex: str, gate_mode: str = "human") -> str:
    import yaml

    spec = yaml.safe_load((EXAMPLES / ex / "task_spec.yaml").read_text())
    r = client.post("/runs", json={"description": spec["title"], "data_dir": str(EXAMPLES / ex / "data"),
                                   "task_spec": spec, "gate_mode": gate_mode})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def test_gate1_pause_and_resume_via_api(client_and_orch):
    client, o = client_and_orch
    rid = _create(client, "shelf_gap_detection")
    o._set_opts(rid, build_wheel=False)
    assert o.drive(rid).value == "awaiting_gate1"
    assert o.drive(rid).value == "awaiting_gate1"  # stays paused: nothing advances without a human

    lab = client.get(f"/runs/{rid}/labeling").json()
    assert lab["state"] == "awaiting_gate1" and 1 <= len(lab["tasks"]) <= 50
    t0 = lab["tasks"][0]
    media = client.get(t0["media_url"])
    assert media.status_code == 200 and len(media.content) > 1000
    assert client.get(f"/runs/{rid}/media", params={"path": "/etc/passwd"}).status_code == 403

    # gate 2 before gate 1 is refused
    assert client.post(f"/runs/{rid}/gate2", json={"approve": True}).status_code == 409

    decisions = [{"item_id": t["item_id"], "action": "accept"} for t in lab["tasks"]]
    decisions[0] = {"item_id": t0["item_id"], "action": "fix", "labels": t0["auto_labels"]}  # a fix is fine too
    r = client.post(f"/runs/{rid}/gate1", json={"decisions": decisions})
    assert r.status_code == 200, r.text
    assert r.json()["run"]["state"] == "eval_frozen"
    assert r.json()["run"]["eval_version"].endswith("eval_v1")

    assert o.drive(rid).value == "awaiting_gate2"
    g2 = client.get(f"/runs/{rid}/gate2").json()
    assert g2["winner"] and g2["baseline"] and g2["beats_baseline"]
    lb = client.get(f"/runs/{rid}/leaderboard").json()
    assert len(lb) >= 3

    r = client.post(f"/runs/{rid}/gate2", json={"approve": True})
    assert r.status_code == 200 and r.json()["state"] == "packaging"
    assert o.drive(rid).value == "completed"
    rep = client.get(f"/runs/{rid}/report")
    assert rep.status_code == 200 and "## Leaderboard" in rep.text and "auto-approved" not in rep.text
    z = client.get(f"/runs/{rid}/export")
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert {"pipeline.yaml", "Dockerfile", "manifest.json", "registry.yaml"} <= set(names)
    events = client.get(f"/runs/{rid}/events").json()
    assert any(e["kind"] == "gate1" for e in events)


def test_low_agreement_sends_spec_back(client_and_orch):
    client, o = client_and_orch
    rid = _create(client, "shelf_gap_detection")
    assert o.drive(rid).value == "awaiting_gate1"
    tasks = client.get(f"/runs/{rid}/labeling").json()["tasks"]
    decisions = [{"item_id": t["item_id"], "action": "fix", "labels": {"boxes": []}} for t in tasks]
    r = client.post(f"/runs/{rid}/gate1", json={"decisions": decisions})
    assert r.json()["summary"]["agreement"] < 0.8
    assert r.json()["run"]["state"] == "profiling"  # back to the Spec Agent
    assert o.drive(rid).value == "awaiting_gate1"  # re-drafted eval waits for review again
    # second time: the human can force the freeze
    tasks = client.get(f"/runs/{rid}/labeling").json()["tasks"]
    r = client.post(f"/runs/{rid}/gate1", json={"decisions": [
        {"item_id": t["item_id"], "action": "fix", "labels": {"boxes": []}} for t in tasks]})
    assert r.json()["run"]["state"] == "eval_frozen"  # one revision only, then freeze with corrections


def test_stop_while_waiting(client_and_orch):
    client, o = client_and_orch
    rid = _create(client, "shelf_gap_detection")
    o.drive(rid)
    assert client.post(f"/runs/{rid}/stop").json()["state"] == "stopped"
    assert client.get("/runs/nope").status_code == 404


def test_gate1_bad_input_is_422(client_and_orch):
    client, o = client_and_orch
    rid = _create(client, "shelf_gap_detection")
    o.drive(rid)
    r = client.post(f"/runs/{rid}/gate1", json={"decisions": [{"item_id": "no_such_item", "action": "accept"}]})
    assert r.status_code == 422
