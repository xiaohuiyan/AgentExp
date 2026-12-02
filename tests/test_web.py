"""The web UI's API, offline: a scripted model answers differently with experience in its
prompt, and judges answers that install dependencies as successful."""

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agentexp import ExperienceLibrary  # noqa: E402
from agentexp.llm.base import ScriptedLLM  # noqa: E402
from agentexp.web import create_app  # noqa: E402

TASK = (
    "Make the failing tests of the inventory service pass: pytest fails with "
    "ModuleNotFoundError: No module named 'yaml'"
)
GOOD = "Read pyproject.toml, then run pip install -e . to install the declared dependencies."
BAD = "Wrap the yaml import in try/except so the tests can import the module."


def model(prompt: str) -> str:
    if prompt.startswith("Decide whether an answer"):
        ok = "pip install" in prompt.split("Answer:", 1)[1]
        return json.dumps({"success": ok, "reason": "installs deps" if ok else "edits code"})
    return GOOD if "Experience from earlier tasks" in (model.system or "") else BAD


class Model(ScriptedLLM):
    def complete(self, prompt, *, system=None, max_tokens=None):
        model.system = system
        return super().complete(prompt, system=system, max_tokens=max_tokens)


@pytest.fixture
def lib():
    return ExperienceLibrary.open(":memory:")


@pytest.fixture
def client(lib):
    return TestClient(create_app(lib, Model(model), provider="scripted"))


@pytest.fixture
def seeded(client):
    assert client.post("/api/seed").json()["formed"] > 0
    return client


def test_the_page_and_status_are_served(client):
    assert "AgentExp" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
    status = client.get("/api/status").json()
    assert status["llm"]["provider"] == "scripted" and status["mechanism"].startswith("mech_")


def test_compare_answers_with_and_without_experience(seeded, lib):
    before = len(lib.store.list_usage())
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    assert data["left"]["output"] == BAD and data["right"]["output"] == GOOD
    guidance = data["right"]["guidance"]
    assert guidance["items"] and "Experience from earlier tasks" in guidance["rendered"]
    funnel = data["right"]["funnel"]
    assert funnel["retrieved"] >= funnel["selected"] >= funnel["supplied"] > 0
    # One consultation recorded; inspection for the funnel records none, and no unit changed.
    assert len(lib.store.list_usage()) == before + 1
    assert lib.units(status="candidate") == []


def test_judging_and_learning_close_the_loop(seeded, lib):
    data = seeded.post("/api/compare", json={"task": TASK, "task_family": "python-test-repair"}).json()
    cid = data["id"]
    assert seeded.post("/api/learn", json={"compare_id": cid}).status_code == 422

    right = seeded.post("/api/judge", json={"compare_id": cid, "side": "right", "success": True,
                                            "feedback": "installed the declared package"}).json()
    assert right["success"] and right["source"] == "human"
    event = lib.store.list_usage()[-1]
    assert event.outcome == "success" and event.applied == event.supplied

    left = seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "auto": True}).json()
    assert left["success"] is False and left["source"] == "model"

    learned = seeded.post("/api/learn", json={"compare_id": cid}).json()
    assert learned["formed"] and learned["decisions"]
    assert lib.store.list_usage()[-1].trajectory_id is not None
    assert seeded.post("/api/learn", json={"compare_id": cid}).status_code == 409


def test_search_inspects_without_recording_use(seeded, lib):
    before = len(lib.store.list_usage())
    data = seeded.post("/api/search", json={"query": TASK}).json()
    assert data["candidates"] and data["decision"] == "use"
    assert {c["outcome"] for c in data["candidates"]} <= {"selected", "excluded", "not reached"}
    assert data["guidance"]["rendered"]
    assert len(lib.store.list_usage()) == before


def test_unit_details_show_keys_evidence_and_history(seeded):
    units = seeded.get("/api/units", params={"status": "admitted"}).json()
    assert units and all(u["status"] == "admitted" for u in units)
    detail = seeded.get(f"/api/units/{units[0]['id']}").json()
    assert detail["keys"] and detail["history"] and detail["summary"]["id"] == units[0]["id"]
    assert all(e["steps"] for e in detail["evidence"])
    assert seeded.get("/api/units/exp_missing").status_code == 404


def test_trajectories_are_formed_from_pasted_json(client, lib):
    trajectory = {
        "task": "Make the failing tests pass",
        "steps": [
            {"action": "run: pytest", "observation": "ModuleNotFoundError: No module named 'yaml'",
             "error": "ModuleNotFoundError: No module named 'yaml'"},
            {"action": "run: pip install -e .", "observation": "installed"},
            {"action": "run: pytest", "observation": "3 passed"},
        ],
        "outcome": "success",
    }
    data = client.post("/api/trajectories", json={"content": json.dumps(trajectory)}).json()
    assert data["formed"] and lib.store.get_trajectory(data["trajectory_id"])
    messages = [
        {"role": "user", "content": "Fix the tests"},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function",
         "function": {"name": "bash", "arguments": "{\"cmd\": \"pytest\"}"}}]},
        {"role": "tool", "tool_call_id": "1", "content": "3 passed"},
    ]
    ok = client.post("/api/trajectories", json={"format": "openai", "content": json.dumps(messages),
                                                "outcome": "success"})
    assert ok.status_code == 200
    bad = client.post("/api/trajectories", json={"content": "not json"})
    assert bad.status_code == 422


def test_maintenance_previews_before_applying(client, lib):
    client.post("/api/trajectories", json={"content": json.dumps({
        "task": "t", "outcome": "success",
        "steps": [{"action": "run: pip install -e .", "observation": "ok"}]}), "maintain": False})
    preview = client.post("/api/maintain", json={"dry_run": True}).json()
    assert preview["applied"] is False and lib.units(status="admitted") == []
    applied = client.post("/api/maintain", json={"dry_run": False}).json()
    assert applied["applied"] is True


def test_batch_evaluation_runs_on_a_copy(seeded, lib):
    before = sorted((u.id, u.version, u.status) for u in lib.units())
    usage = len(lib.store.list_usage())
    data = seeded.post("/api/eval", json={"tasks": [{"task": TASK}, {"task": TASK + " again"}]}).json()
    assert data["success"]["a"] == 1.0 and data["success"]["b"] == 0.0
    assert len(data["transitions"]["only_with"]) == 2
    assert sorted((u.id, u.version, u.status) for u in lib.units()) == before
    assert len(lib.store.list_usage()) == usage


def test_experience_page_groups_cards_with_their_sources(seeded, lib):
    data = seeded.get("/api/experience").json()
    admitted = lib.units(status="admitted")
    assert data["overview"]["units"] == len(admitted) > 0
    assert data["overview"]["trajectories"] >= 2
    cards = [c for g in data["groups"] for c in g["units"]]
    assert {c["id"] for c in cards} == {u.id for u in admitted}
    assert {g["family"] for g in data["groups"]} >= {"python-test-repair"}
    procedure = next(c for c in cards if c["form"] == "procedural")
    assert procedure["guidance"]["steps"]
    for card in cards:
        assert card["sources"] and all(s["task"] and s["steps"] for s in card["sources"])
        assert set(card["usage"]) == {"supplied", "applied", "success"}
    lessons = seeded.get("/api/experience", params={"form": "semantic", "sort": "recent"}).json()
    assert all(c["form"] == "semantic" for g in lessons["groups"] for c in g["units"])
    assert seeded.get("/api/experience", params={"q": "no such text"}).json()["groups"] == []
