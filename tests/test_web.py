"""The web UI's API, offline: a scripted model answers differently with experience in its
prompt, and judges answers that install dependencies as successful."""

import json
import os
import threading
import time

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agentexp import ExperienceLibrary  # noqa: E402
from agentexp.agent import AnswerAgent, split_applied  # noqa: E402
from agentexp.llm.base import PerThreadUsage, ScriptedLLM  # noqa: E402
from agentexp.model import Trajectory  # noqa: E402
from agentexp.web import create_app  # noqa: E402

TASK = (
    "Make the failing tests of the inventory service pass: pytest fails with "
    "ModuleNotFoundError: No module named 'yaml'"
)
GOOD = "Read pyproject.toml, then run pip install -e . to install the declared dependencies."
BAD = "Wrap the yaml import in try/except so the tests can import the module."
GOOD_WEB = GOOD + " PyYAML is the distribution that provides yaml [1]."
BAD_WEB = BAD + " PyYAML is the distribution that provides yaml [1]."


_local = threading.local()


def model(prompt: str) -> str:
    if prompt.startswith("Compare two answers"):
        a, b = prompt.split("Answer A:", 1)[1].split("Answer B:", 1)
        a_ok, b_ok = "pip install" in a, "pip install" in b.split("Judge each answer", 1)[0]
        return json.dumps({
            "analysis": "- one installs the declared dependency\n- the other edits code",
            "a_success": a_ok, "a_reason": "installs deps" if a_ok else "edits code",
            "b_success": b_ok, "b_reason": "installs deps" if b_ok else "edits code",
            "better": "tie" if a_ok == b_ok else "A" if a_ok else "B",
            "reason": "installing the declared package fixes the cause",
        })
    if prompt.startswith("Decide whether an answer"):
        ok = "pip install" in prompt.split("Answer:", 1)[1]
        return json.dumps({"success": ok, "reason": "installs deps" if ok else "edits code"})
    system = getattr(_local, "system", None) or ""
    has_exp = "Experience from earlier tasks" in system
    if "Web search results" in system:
        return GOOD_WEB if has_exp else BAD_WEB
    return GOOD if has_exp else BAD


class FakeSearch:
    name = "fake"

    def __init__(self, error=None):
        self.queries = []
        self.error = error

    def search(self, query, max_results=5):
        from agentexp.search import SearchError, SearchResult

        self.queries.append((query, max_results))
        if self.error:
            raise SearchError(self.error)
        return [
            SearchResult(
                title="PyYAML",
                url="https://pypi.org/project/PyYAML/",
                content="YAML parser and emitter for Python; import yaml.",
            ),
        ]


class Model(ScriptedLLM):
    def complete(self, prompt, *, system=None, max_tokens=None):
        _local.system = system
        return super().complete(prompt, system=system, max_tokens=max_tokens)


@pytest.fixture
def lib():
    return ExperienceLibrary.open(":memory:")


@pytest.fixture
def search():
    return FakeSearch()


@pytest.fixture
def client(lib, search):
    return TestClient(create_app(lib, Model(model), provider="scripted", search=search))


@pytest.fixture
def seeded(client):
    assert client.post("/api/seed").json()["formed"] > 0
    return client


def test_the_page_and_status_are_served(client):
    page = client.get("/")
    assert "AgentExp" in page.text and page.headers["cache-control"] == "no-cache"
    script = client.get("/static/app.js")
    assert script.status_code == 200 and script.headers["cache-control"] == "no-cache"
    status = client.get("/api/status").json()
    assert status["llm"]["provider"] == "scripted" and status["mechanism"].startswith("mech_")


def test_compare_answers_with_web_only_vs_experience_and_web(seeded, lib, search):
    before = len(lib.store.list_usage())
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    assert "web" not in data
    assert data["left"]["output"] == BAD_WEB and data["right"]["output"] == GOOD_WEB
    assert search.queries == [(TASK, 5)]
    assert data["search"]["provider"] == "fake" and data["search"]["error"] is None
    guidance = data["right"]["guidance"]
    assert guidance["items"] and "Experience from earlier tasks" in guidance["rendered"]
    funnel = data["right"]["funnel"]
    assert funnel["retrieved"] >= funnel["selected"] >= funnel["supplied"] > 0
    # One consultation recorded; inspection for the funnel records none, and no unit changed.
    assert len(lib.store.list_usage()) == before + 1
    assert lib.units(status="candidate") == []
    # No family given: the one most supplied units share is suggested for learning.
    assert data["suggested_family"] == "python-test-repair"


def test_web_only_routes_experience_selection_to_decision_model(monkeypatch, search):
    import io

    from agentexp.model import Conditions, ExperienceUnit, Lesson
    from agentexp.organization import index_unit
    from agentexp.settings import Settings, open_library_for_settings

    monkeypatch.setenv("AGENTEXP_DECISION_MODEL", "decision-model")
    monkeypatch.setenv("DASHSCOPE_WORKSPACE_ID", "test-ws")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "private-key")
    monkeypatch.setenv("AGENTEXP_DECISION_MIN_CONFIDENCE", "0.5")
    requests = []

    def decide(req, timeout):
        body = json.loads(req.data)
        requests.append(body)
        answers = {
            ref: {"type": "choice", "choice": "P1" if ref == "E1" else "skip", "confidence": 0.9}
            for ref in body["questions"]
        }
        return io.BytesIO(json.dumps({"answers": answers, "usage": {"input_tokens": 88}}).encode())

    def main(prompt):
        if "decisions" in prompt:
            return json.dumps({"decisions": [{"decision": "How to install?", "query": "yaml"}]})
        return model(prompt)

    monkeypatch.setattr("urllib.request.urlopen", decide)
    settings = Settings(db=":memory:", library_dir="", embedder_provider="bm25")
    llm = Model(main, name="answer-model")
    lib = open_library_for_settings(":memory:", settings, llm)
    try:
        client = TestClient(create_app(lib, llm, settings=settings, search=search))
        unit = ExperienceUnit(
            goal="Fix ModuleNotFoundError for yaml", guidance=Lesson(text=GOOD),
            conditions=Conditions(when="pytest fails to import yaml"), status="admitted",
        )
        lib.store.put_unit(unit)
        index_unit(lib.store, None, unit)
        assert client.get("/api/status").json()["decision_model"] == "aliyun:decision-model"
        result = client.post("/api/compare/stream", json={"task": TASK})
        events = stream_events(result)
        models = {
            e["step"]: e["model"] for e in events
            if e["type"] == "model" and e["phase"] == "start"
        }
        assert models["select"] == "aliyun:decision-model"
        assert all(models[k] == "answer-model" for k in ("plan", "left", "right"))
        assert len(requests) == 1 and search.queries == [(TASK, 5)]
        assert events[-1]["data"]["right"]["guidance"]["items"]
        assert "private-key" not in result.text
    finally:
        lib.close()


def test_compare_traces_each_step_of_the_consultation(seeded, lib):
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    right = data["right"]
    trace = right["trace"]
    assert trace["trigger"] == "manual" and trace["analysis"]["staged"] is False
    assert trace["query"]["task"] == TASK
    candidates = trace["retrieval"]["candidates"]
    assert len(candidates) == right["funnel"]["retrieved"] == trace["retrieval"]["count"]
    assert {c["outcome"] for c in candidates} <= {"selected", "excluded", "not_reached"}
    selected = trace["selection"]["selected"]
    assert [s["unit_id"] for s in selected] == [i["unit_id"] for i in right["guidance"]["items"]]
    assert all("checks" in s and "score" in s for s in selected)
    assert len(trace["adaptation"]["items"]) == len(right["guidance"]["items"])
    assert trace["prompt"]["chars"] == len(right["guidance"]["rendered"])
    assert "applied" in trace["answer"]
    # The trace is kept with the session turn, so a reload shows it again.
    turn = seeded.get(f"/api/sessions/{data['session_id']}").json()["turns"][-1]
    assert turn["data"]["right"]["trace"]["query"]["task"] == TASK


class ThinkingModel(Model):
    """Returns its reasoning apart from the answer, as GLM / DeepSeek / Claude do."""

    last_reasoning = PerThreadUsage()

    def complete(self, prompt, *, system=None, max_tokens=None):
        out = super().complete(prompt, system=system, max_tokens=max_tokens)
        self.last_reasoning = f"thinking about: {prompt[:20]}"
        return out


def stream_events(response):
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_model_event_ids_stay_unique_when_call_identity_is_reused():
    from agentexp.llm.base import ModelCall
    from agentexp.web.app import _Steps

    steps = _Steps(stream=False)
    call = ModelCall("task", None, "test")
    for _ in range(3):
        call.done = False
        steps.watcher(call)
        call.done = True
        steps.watcher(call)
    assert [event["id"] for event in steps.log] == [1, 1, 2, 2, 3, 3]


def test_compare_streams_each_step_and_reasoning_then_the_result(lib, search):
    client = TestClient(create_app(lib, ThinkingModel(model), provider="scripted", search=search))
    assert client.post("/api/seed").json()["formed"] > 0
    before = len(lib.store.list_usage())
    response = client.post("/api/compare/stream", json={"task": TASK, "staged": True})
    events = stream_events(response)
    stages = [e for e in events if e["type"] == "stage"]
    done = {e["step"] for e in stages if e["status"] == "done"}
    assert {"search", "plan", "query", "retrieve", "select", "adapt", "left", "right",
            "check"} <= done
    # Every step that starts ends, after it starts.
    for e in stages:
        if e["status"] == "start":
            assert any(d["step"] == e["step"] and d["status"] == "done" for d in stages)
    search_done = next(e for e in stages if e["step"] == "search" and e["status"] == "done")
    assert search_done["results"][0]["title"] == "PyYAML" and search_done["error"] is None
    # Steps run side by side, yet each model call is told under the step that made it.
    calls = [e for e in events if e["type"] == "model"]
    starts = {e["id"]: e for e in calls if e["phase"] == "start"}
    ends = {e["id"]: e for e in calls if e["phase"] == "end"}
    assert starts and starts.keys() == ends.keys()
    assert all(ends[i]["step"] == starts[i]["step"] for i in starts)
    by_step = {e["step"]: e for e in starts.values()}
    assert "Experience from earlier tasks" not in by_step["left"]["system"]
    assert "Experience from earlier tasks" in by_step["right"]["system"]
    assert "decisions" in by_step["plan"]["prompt"] and "check" in by_step
    assert all(e["reasoning"].startswith("thinking about:") for e in ends.values())
    result = events[-1]
    assert result["type"] == "result"
    data = result["data"]
    assert data["left"]["output"] == BAD_WEB and data["right"]["staged"] is True
    assert len(lib.store.list_usage()) == before + 1
    # The steps are kept with the turn, so a reloaded session shows them again.
    turn = client.get(f"/api/sessions/{data['session_id']}").json()["turns"][-1]
    assert turn["steps"] == [e for e in events if e["type"] in ("stage", "model")]


def test_compare_without_stream_keeps_the_steps_too(seeded):
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    turn = seeded.get(f"/api/sessions/{data['session_id']}").json()["turns"][-1]
    done = {e["step"] for e in turn["steps"] if e.get("status") == "done"}
    assert {"search", "retrieve", "select", "adapt", "left", "right"} <= done


def test_compare_stream_refuses_a_bad_request_before_streaming(seeded):
    response = seeded.post("/api/compare/stream", json={"task": TASK, "library_ids": []})
    assert response.status_code == 422


def test_compare_stream_reports_a_failed_search_and_stores_nothing(lib):
    client = TestClient(
        create_app(lib, Model(model), provider="scripted", search=FakeSearch(error="down"))
    )
    events = stream_events(client.post("/api/compare/stream", json={"task": TASK}))
    assert events[-1]["type"] == "error" and "down" in events[-1]["message"]
    assert events[-1]["status"] == 502
    assert client.get("/api/sessions").json() == []


def test_disagreeing_verdicts_are_flagged_and_learning_can_skip_admission(seeded, lib):
    cid = seeded.post("/api/compare", json={"task": TASK}).json()["id"]
    human = seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "success": True}).json()
    assert human["conflict"] is False
    model = seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "auto": True}).json()
    assert model["success"] is False and model["conflict"] is True
    learned = seeded.post("/api/learn", json={"compare_id": cid, "maintain": False,
                                              "task_family": "web-family"}).json()
    assert learned["formed"] and learned["decisions"] == []
    units = [lib.get(u["id"]) for u in learned["formed"]]
    assert {u.status for u in units} == {"candidate"}
    assert {u.task_family for u in units} == {"web-family"}


def test_judging_and_learning_close_the_loop(seeded, lib):
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    cid = data["id"]
    assert seeded.post("/api/learn", json={"compare_id": cid}).status_code == 422

    right = seeded.post("/api/judge", json={"compare_id": cid, "side": "right", "success": True,
                                            "feedback": "installed the declared package"}).json()
    assert right["success"] and right["source"] == "human"
    event = lib.store.list_usage()[-1]
    assert event.outcome == "success" and event.applied == event.supplied

    left = seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "auto": True}).json()
    assert left["success"] is False and left["source"] == "model"

    learned = seeded.post("/api/learn", json={"compare_id": cid,
                                              "task_family": data["suggested_family"]}).json()
    assert learned["formed"] and learned["decisions"]
    assert lib.store.list_usage()[-1].trajectory_id is not None
    change = {"compare_id": cid, "side": "right", "success": False}
    assert seeded.post("/api/judge", json=change).status_code == 409
    assert lib.store.list_usage()[-1].outcome == "success"
    assert seeded.post("/api/learn", json={"compare_id": cid}).status_code == 409


@pytest.mark.parametrize("swap", [False, True])
def test_contrast_names_the_better_answer_whatever_the_order(seeded, lib, monkeypatch, swap):
    monkeypatch.setattr("agentexp.web.app.random.random", lambda: 0.1 if swap else 0.9)
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    res = seeded.post("/api/contrast", json={"compare_id": data["id"]}).json()
    c = res["comparison"]
    assert c["better"] == "right" and c["analysis"] and c["reason"]
    assert c["right"]["success"] is True and c["left"]["success"] is False
    # Unjudged sides take the model's verdicts, and the consultation outcome is recorded.
    judged = res["judgements"]
    assert judged["right"]["source"] == "model" and judged["right"]["success"] is True
    assert judged["left"]["success"] is False and judged["left"]["feedback"] == "edits code"
    assert lib.store.list_usage()[-1].outcome == "success"
    turn = seeded.get(f"/api/sessions/{data['session_id']}").json()["turns"][-1]
    assert turn["comparison"]["better"] == "right"


def test_contrast_keeps_a_persons_verdict_and_feeds_learning(seeded, lib):
    cid = seeded.post("/api/compare", json={"task": TASK}).json()["id"]
    seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "success": True,
                                    "feedback": "good enough"})
    judged = seeded.post("/api/contrast", json={"compare_id": cid}).json()["judgements"]
    assert judged["left"] == {"success": True, "feedback": "good enough", "source": "human",
                              "conflict": False}
    assert judged["right"]["source"] == "model"
    learned = seeded.post("/api/learn", json={"compare_id": cid, "maintain": False}).json()
    assert learned["formed"]
    stored = [t for t in lib.store.list_trajectories() if t.attempt_group == cid]
    notes = {t.tags[0]: t.feedback[0].text for t in stored}
    assert notes["web:left"].startswith("good enough Judged worse than the other answer")
    assert "Judged better than the other answer" in notes["web:right"]
    # After learning, a new comparison changes no verdict.
    again = seeded.post("/api/contrast", json={"compare_id": cid}).json()
    assert again["judgements"]["left"]["source"] == "human"


def test_contrast_is_blind_and_maps_a_swapped_order_back():
    from agentexp.agent import AnswerAgent

    llm = ScriptedLLM(model)
    agent = AnswerAgent(llm)
    for swap in (False, True):
        result, _ = agent.contrast(TASK, BAD, GOOD, swap=swap)
        assert result.better == "right" and result.right.success and not result.left.success
        prompt = llm.calls[-1].prompt
        first = prompt.split("Answer A:", 1)[1].split("Answer B:", 1)[0]
        assert (GOOD in first) is swap
        assert "experience" not in prompt.lower()
    assert AnswerAgent(ScriptedLLM(["not json"])).contrast(TASK, BAD, GOOD)[0] is None


def test_contrast_needs_two_answers_and_a_usable_reply(lib):
    def down(prompt):
        raise ConnectionError("connection refused")

    client = TestClient(create_app(lib, ScriptedLLM(down), provider="scripted",
                                   search=FakeSearch()))
    cid = client.post("/api/compare", json={"task": "Fix the failing import"}).json()["id"]
    assert client.post("/api/contrast", json={"compare_id": cid}).status_code == 422


def test_search_inspects_without_recording_use(seeded, lib):
    before = len(lib.store.list_usage())
    data = seeded.post("/api/search", json={"query": TASK}).json()
    assert data["candidates"] and data["decision"] == "use"
    assert {c["outcome"] for c in data["candidates"]} <= {"selected", "excluded", "not reached"}
    assert data["guidance"]["rendered"]
    assert len(lib.store.list_usage()) == before


def test_search_streams_each_step_then_the_result(seeded, lib):
    before = len(lib.store.list_usage())
    response = seeded.post("/api/search/stream", json={"query": TASK, "plan": True})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    stages = [(e["stage"], e["status"]) for e in events if e["type"] == "stage"]
    assert stages[:2] == [("plan", "start"), ("plan", "done")]
    assert ("query", "done") in stages and ("retrieve", "done") in stages
    assert stages[-1] == ("adapt", "done")
    calls = [e for e in events if e["type"] == "model"]
    # The planning call: its prompt as it starts, the model's reply as it ends.
    assert calls[0]["stage"] == "plan" and calls[0]["phase"] == "start"
    assert "decisions" in calls[0]["prompt"]
    assert calls[1]["phase"] == "end" and calls[1]["id"] == calls[0]["id"]
    result = events[-1]
    assert result["type"] == "result" and result["data"]["guidance"]["rendered"]
    shown = result["data"]["candidates"]
    assert shown and {c["outcome"] for c in shown} <= {"selected", "excluded"}
    assert result["data"]["retrieved"] == len(shown) + result["data"]["not_reached"]
    assert len(lib.store.list_usage()) == before


def test_search_stream_ids_stay_unique_when_call_identity_is_reused(seeded, monkeypatch):
    from contextlib import contextmanager

    from agentexp.llm.base import ModelCall

    @contextmanager
    def repeated_calls(watcher):
        call = ModelCall("task", None, "test")
        for _ in range(3):
            call.done = False
            watcher(call)
            call.done = True
            watcher(call)
        yield

    monkeypatch.setattr("agentexp.web.app.watch_calls", repeated_calls)
    response = seeded.post("/api/search/stream", json={"query": TASK})
    events = [json.loads(line) for line in response.text.splitlines() if line.strip()]
    assert events[-1]["type"] == "result"
    assert [e["id"] for e in events if e["type"] == "model"] == [1, 1, 2, 2, 3, 3]


def test_search_stream_refuses_a_bad_request_before_streaming(seeded):
    response = seeded.post("/api/search/stream", json={"query": TASK, "library_ids": []})
    assert response.status_code == 422


def test_unit_details_show_keys_evidence_and_history(seeded):
    units = seeded.get("/api/units", params={"status": "admitted"}).json()["units"]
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


def test_malformed_transcripts_are_refused_not_crashed_on(client):
    for fmt in ("openai", "anthropic"):
        bad = client.post("/api/trajectories", json={"format": fmt, "content": '["a", "b"]'})
        assert bad.status_code == 422


def test_a_provider_error_is_shown_as_the_answer_error(lib):
    def down(prompt):
        raise ConnectionError("connection refused")

    client = TestClient(
        create_app(lib, ScriptedLLM(down), provider="scripted", search=FakeSearch())
    )
    data = client.post("/api/compare", json={"task": "Fix the failing import"}).json()
    assert data["left"]["error"] == "ConnectionError: connection refused"
    assert data["right"]["error"] and data["left"]["output"] == ""
    judged = client.post(
        "/api/judge", json={"compare_id": data["id"], "side": "left", "auto": True}
    )
    assert judged.status_code == 502


def test_experience_is_formed_from_stored_trajectories(client, lib):
    steps = [{"action": "run: pip install -e .", "observation": "installed"}]
    first = lib.add_trajectory(Trajectory(task="Fix the tests", steps=steps, outcome="success"))
    lib.add_trajectory(Trajectory(task="Read: notes", steps=steps, tags=["document"]))
    lib.add_trajectory(Trajectory(task="Withdrawn", steps=steps, tags=["invalidated"]))
    [listed] = client.get("/api/trajectories").json()["trajectories"]
    assert listed == {
        "id": first.id,
        "task": "Fix the tests",
        "outcome": "success",
        "steps": 1,
        "task_family": first.task_family,
        "project": None,
        "created_at": first.created_at.isoformat(),
        "units": 0,
    }
    assert client.get("/api/trajectories?outcome=failure").json()["trajectories"] == []
    assert client.get("/api/trajectories?q=nothing").json()["trajectories"] == []
    data = client.post("/api/trajectories/form", json={"ids": [first.id]}).json()
    assert data["formed"] and data["decisions"]
    [listed] = client.get("/api/trajectories?project=general").json()["trajectories"]
    assert listed["units"] > 0
    assert client.post("/api/trajectories/form", json={"ids": ["traj_nope"]}).status_code == 404
    assert client.post("/api/trajectories/form", json={"ids": []}).status_code == 422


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
    job = seeded.post("/api/eval", json={"tasks": [{"task": TASK}, {"task": TASK + " again"}]}).json()
    assert job["status"] == "running" and job["total"] == 4
    for _ in range(200):
        job = seeded.get(f"/api/eval/{job['id']}").json()
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "finished" and job["done"] == 4, job["error"]
    data = job["result"]
    assert data["success"]["a"] == 1.0 and data["success"]["b"] == 0.0
    assert len(data["transitions"]["only_with"]) == 2
    assert sorted((u.id, u.version, u.status) for u in lib.units()) == before
    assert len(lib.store.list_usage()) == usage


def test_multi_library_preparation_is_independent_of_order(tmp_path):
    from agentexp.model import Cost

    with ExperienceLibrary.open(":memory:") as lib:
        lib._spend("formation", Cost(llm_calls=2))
        path = tmp_path / "second.db"
        with ExperienceLibrary.open(path) as other:
            other._spend("maintenance", Cost(llm_calls=5))
        c = TestClient(create_app(lib, Model(model), search=FakeSearch()))
        first = c.get("/api/libraries").json()["default_library"]
        second = c.post("/api/libraries", json={"name": "Other", "path": str(path)}).json()["id"]
        for ids in ([first, second], [second, first]):
            body = {"tasks": [{"task": TASK}], "library_ids": ids}
            job = c.post("/api/eval", json=body).json()
            result = _finish(c, "/api/eval", job)["result"]
            assert result["preparation"]["llm_calls"] == 7


def _finish(client, path, job):
    for _ in range(200):
        job = client.get(f"{path}/{job['id']}").json()
        if job["status"] != "running":
            break
        time.sleep(0.05)
    assert job["status"] == "finished", job["error"]
    return job


def test_assessment_audits_each_declared_question_on_a_copy(seeded, lib):
    before = sorted((u.id, u.version, u.status) for u in lib.units())
    usage = len(lib.store.list_usage())
    unit = next(u for u in lib.units(status="admitted") if u.form == "semantic")
    reference = {
        "evidential_support": {
            unit.id: [{"claim_id": "s1", "text": "ModuleNotFoundError", "kind": "observation"}]
        },
        "actionability": {
            unit.id: {
                "decisions": [
                    {"decision_id": "d1", "description": "what to run", "keywords": ["install"]},
                    {"decision_id": "d2", "description": "which version", "keywords": ["semver"]},
                ]
            }
        },
        "coverage": [
            {"requirement_id": "r1", "description": "install deps", "keywords": ["install"]},
            {"requirement_id": "r2", "description": "roll back", "keywords": ["rollback"]},
        ],
        "validity": {"known_invalid": ["exp_gone"], "required_valid": [unit.id]},
    }
    body = {"reference": reference, "coherence": True, "queries": ["Rotate TLS certificates"]}
    job = seeded.post("/api/assess", json=body).json()
    assert job["status"] == "running"
    result = _finish(seeded, "/api/assess", job)["result"]
    assert result["review"]["reviewed"] == 0 and result["queries"] == 1
    assert {f["kind"] for f in result["findings"]} >= {"unreachable"}
    data = result["audit"]
    report = data["report"]
    # Declared questions are audited, the others are not, and nothing is collapsed.
    assert report["correctness"] == {} and report["applicability"] == {}
    action = report["actionability"][unit.id]
    assert (action["answered"], action["missing"], action["answered_rate"]) == (1, 1, 0.5)
    assert report["evidential_support"][unit.id]["observations"]["total"] == 1
    assert report["coverage"]["covered"] == 1 and report["coverage"]["uncovered"] == 1
    assert report["validity"]["selective_repair_success"] is True
    # Coherence runs without a reference, over discovered pairs, by relations alone.
    assert report["coherence"]["scorer"] == "relations" and report["coherence"]["denominator"] > 0
    assert data["units"][unit.id]["status"] == "admitted"
    assert result["cost"]["llm_calls"] == 0
    # A second audit compares coherence with the first.
    job = seeded.post("/api/assess", json={"coherence": True}).json()
    again = _finish(seeded, "/api/assess", job)["result"]
    assert again["audit"]["report"]["coherence_revision"]["before_conflicts"] == 0
    assert sorted((u.id, u.version, u.status) for u in lib.units()) == before
    assert len(lib.store.list_usage()) == usage


def test_assessment_refuses_a_malformed_reference(seeded):
    res = seeded.post("/api/assess", json={"reference": {"corectness": {}}})
    assert res.status_code == 422 and "corectness" in res.json()["detail"]
    res = seeded.post("/api/assess", json={"reference": {"correctness": {"exp_nope": []}}})
    assert res.status_code == 422 and "exp_nope" in res.json()["detail"]


def test_experience_overview_returns_aggregate_metrics_only(seeded, lib):
    data = seeded.get("/api/experience").json()
    all_units = lib.units()
    admitted = lib.units(status="admitted")
    assert "groups" not in data
    assert data["overview"]["total"] == len(all_units) > 0
    assert data["overview"]["admitted"] == len(admitted) > 0
    assert data["overview"]["trajectories"] >= 2
    assert set(data["overview"]["usage"]) == {"supplied", "applied", "success", "success_rate"}
    assert data["admitted"]["units"] == len(admitted)
    assert data["candidate"]["units"] == len(lib.units(status="candidate"))
    assert sum(row["total"] for row in data["by_family"]) == len(all_units)
    assert {row["family"] for row in data["by_family"]} >= {"python-test-repair"}
    assert sum(row["total"] for row in data["by_project"]) == len(all_units)
    assert any(row["project"] is None for row in data["by_project"])


def test_units_are_paged_newest_first_and_filtered_in_the_store(seeded, lib):
    every = sorted(lib.units(), key=lambda u: u.updated_at, reverse=True)
    first = seeded.get("/api/units", params={"limit": 2}).json()
    assert first["total"] == len(every) > 2
    assert [u["id"] for u in first["units"]] == [u.id for u in every[:2]]
    rest = seeded.get("/api/units", params={"limit": 1000, "offset": 2}).json()
    assert [u["id"] for u in rest["units"]] == [u.id for u in every[2:]]
    some = every[0]
    word = some.title.split()[0].upper()
    found = seeded.get("/api/units", params={"q": word}).json()
    assert some.id in {u["id"] for u in found["units"]}
    assert found["total"] == sum(
        word.lower() in f"{u.title}\n{u.guidance_text()}".lower() for u in every
    )
    assert seeded.get("/api/units", params={"limit": 0}).status_code == 422


def test_experience_overview_is_cached_until_the_library_changes(seeded, lib, monkeypatch):
    first = seeded.get("/api/experience").json()
    calls = []
    real = lib.store.list_usage
    monkeypatch.setattr(lib.store, "list_usage", lambda: calls.append(1) or real())
    assert seeded.get("/api/experience").json() == first and calls == []
    lib.store.set_meta("touched", "1")
    after = seeded.get("/api/experience").json()
    assert calls == [1] and after["overview"]["total"] == first["overview"]["total"]


# --- theory learning ------------------------------------------------------------------------

ARTICLE = """# Fixing test failures

## Dependencies

When tests fail with ModuleNotFoundError, read the declared dependencies before editing code.
"""
READ = {
    "lessons": [{
        "goal": "Diagnose test ModuleNotFoundError failures",
        "text": "On ModuleNotFoundError, read the declared dependencies before editing code.",
        "analysis": "A ModuleNotFoundError usually indicates a declared package is not installed.",
        "decision_guide": "Check declared dependencies before editing code because code changes cannot fix missing installs.",
        "when": "A Python test run fails with ModuleNotFoundError",
        "scope": "Python projects",
        "evidence_spans": [[0, 0]],
        "quote": "read the declared dependencies before editing code",
    }],
    "procedures": [],
}


REVIEW = {
    "scores": [
        {"criterion": c, "score": 4, "comment": "ok"}
        for c in [
            "evidential_support",
            "actionability",
            "applicability",
            "reasoning",
            "generality",
        ]
    ],
    "feedback": "Clear and grounded; state when not to follow it.",
}


@pytest.fixture
def reading_client():
    def respond(prompt):
        return json.dumps(REVIEW if prompt.startswith("You review") else READ)

    lib = ExperienceLibrary.open(":memory:", llm=ScriptedLLM(respond))
    return lib, TestClient(create_app(lib, lib.llm, provider="scripted"))


LONG_TEXT = "\n\n".join("word " * 200 for _ in range(100))  # several reading windows


def test_reading_call_limit_is_set_per_request(reading_client):
    _, client = reading_client
    refused = client.post("/api/documents", json={"text": LONG_TEXT, "max_windows": 1})
    assert refused.status_code == 422
    detail = refused.json()["detail"]
    assert detail["code"] == "read_limit" and detail["limit"] == 1 and detail["max"] == 200
    assert detail["needed"] > 1 and f"at least {detail['needed']}" in detail["message"]
    read = client.post("/api/documents",
                       json={"text": LONG_TEXT, "max_windows": 200, "review": False})
    assert read.status_code == 200
    too_many = client.post("/api/documents", json={"text": LONG_TEXT, "max_windows": 201})
    assert too_many.status_code == 422


def test_reading_limits_are_raised_from_the_page_and_saved(tmp_path, monkeypatch):
    c, _, _ = _settings_app(tmp_path, monkeypatch)
    status = c.get("/api/status").json()
    data = c.post("/api/settings/reading", json={"max_windows": 60}).json()
    assert data["settings"]["reading_max_windows"] == 60
    assert data["settings"]["reading_max_units"] == 12
    saved = yaml.safe_load((tmp_path / "settings.yaml").read_text(encoding="utf-8"))
    assert saved["reading"] == {"max_units": 12, "max_windows": 60}
    assert c.get("/api/status").json() == status  # same library and model
    assert c.post("/api/settings/reading", json={"max_windows": 500}).status_code == 422
    assert c.post("/api/settings/reading", json={"max_units": 100}).status_code == 200
    assert c.post("/api/settings/reading", json={"max_units": 101}).status_code == 422


def test_reading_uses_the_limits_of_the_settings(reading_client):
    lib, client = reading_client
    longer = "\n\n".join("word " * 200 for _ in range(600))  # more windows than the default 20
    refused = client.post("/api/documents", json={"text": longer})
    assert refused.status_code == 422 and refused.json()["detail"]["limit"] == 20
    # an embedded app has read-only settings
    assert client.post("/api/settings/reading", json={"max_windows": 60}).status_code == 403


def test_documents_are_read_from_pasted_text(reading_client):
    lib, client = reading_client
    data = client.post("/api/documents", json={"text": ARTICLE, "source": "notes",
                                               "task_family": "python-test-repair"}).json()
    assert data["document"]["title"] == "Fixing test failures"
    assert data["document"]["passages"] == 1
    assert [d["operation"] for d in data["decisions"]] == ["admit"]
    unit = data["formed"][0]
    assert unit["source"] == "doc:Fixing test failures"
    assert unit["evidence"][0]["document"]["source"] == "notes"
    assert "quote:" in unit["evidence"][0]["note"]
    assert unit["review"]["score"] == 4.0 and "when not to follow" in unit["review"]["feedback"]
    assert len(unit["review"]["criteria"]) == 5
    assert lib.store.get_trajectory(data["trajectory_id"])
    xp = client.get("/api/experience").json()
    assert xp["overview"]["documents"] == 1
    assert xp["admitted"]["by_source_kind"]["document"] == 1


def test_a_document_publication_time_is_given_or_refused(reading_client):
    lib, client = reading_client
    data = client.post("/api/documents", json={"text": ARTICLE, "published": "2024年3月",
                                               "review": False}).json()
    assert data["document"]["published"] == "2024-03"
    unit = data["formed"][0]
    assert unit["source_time"] == "2024-03"
    assert lib.get(unit["id"]).source_time == "2024-03"
    bad = client.post("/api/documents", json={"text": ARTICLE, "published": "last spring"})
    assert bad.status_code == 422


def test_documents_are_read_from_uploaded_files_and_urls(reading_client, monkeypatch):
    import base64

    from agentexp.web import app as web_app

    lib, client = reading_client
    upload = {"kind": "file", "filename": "guide.md", "maintain": False,
              "data_base64": base64.b64encode(ARTICLE.encode()).decode()}
    data = client.post("/api/documents", json={**upload, "review": False}).json()
    assert data["formed"][0]["status"] == "candidate" and data["decisions"] == []
    assert data["formed"][0]["review"] is None
    xp = client.get("/api/experience").json()
    assert xp["overview"]["total"] == 1
    assert xp["admitted"]["units"] == 0 and xp["candidate"]["units"] == 1

    monkeypatch.setattr(web_app, "fetch_url", lambda url, title=None, published=None: web_app.read_text(
        ARTICLE, title=title, source=url))
    data = client.post("/api/documents", json={"kind": "url", "url": "https://example.org/a"}).json()
    assert data["document"]["source"] == "https://example.org/a"


def test_existing_experience_is_reviewed_from_the_page(reading_client):
    lib, client = reading_client
    client.post("/api/documents", json={"text": ARTICLE, "review": False})
    [unit] = lib.units()
    job = client.post("/api/assess", json={"review": "missing"}).json()
    assert job["stage"] == "review" and job["total"] == 1
    result = _finish(client, "/api/assess", job)["result"]
    assert result["review"] == {"reviewed": 1, "skipped": 0, "errors": []}
    assert result["audit"] is None and result["cost"]["llm_calls"] == 1
    assert lib.get(unit.id) == unit  # the review is a record; the unit is untouched
    job = client.post("/api/assess", json={"review": "missing"}).json()
    again = _finish(client, "/api/assess", job)
    assert again["result"]["review"]["reviewed"] == 0 and again["result"]["review"]["skipped"] == 1
    xp = client.get("/api/experience").json()
    assert xp["overview"]["reviewed"] == 1 and xp["overview"]["review"] == 4.0
    assert xp["admitted"]["review"] == 4.0
    quality = client.get("/api/quality").json()
    reviews = quality["reviews"]
    assert reviews["units"] == 1 and reviews["reviewed"] == 1 and reviews["score"] == 4.0
    assert reviews["bands"] == {"good": 1, "warn": 0, "bad": 0}
    assert reviews["stats"] == {"min": 4.0, "median": 4.0, "max": 4.0}
    assert [b["count"] for b in reviews["distribution"]] == [0, 0, 0, 0, 0, 0, 1, 0]
    assert all(counts == [0, 0, 0, 1, 0] for counts in reviews["criteria_distribution"].values())
    assert len(reviews["criteria"]) == 5 and reviews["lowest"][0]["feedback"]
    assert [c["survey"] for c in quality["criteria"]] == [True, True, True, False, False]
    assert client.get(f"/api/units/{unit.id}").json()["summary"]["review"]["score"] == 4.0


def test_unreadable_documents_are_refused(reading_client):
    _, client = reading_client
    assert client.post("/api/documents", json={"text": "  "}).status_code == 422
    assert client.post("/api/documents", json={"kind": "file"}).status_code == 422
    bad = {"kind": "file", "filename": "x.txt", "data_base64": "***"}
    assert client.post("/api/documents", json=bad).status_code == 422
    url = client.post("/api/documents", json={"kind": "url", "url": "ftp://example.org/a"})
    assert url.status_code == 422 and "http" in url.json()["detail"]


def test_skills_are_loaded_and_distilled(reading_client, tmp_path):
    lib, client = reading_client
    folder = tmp_path / "triage"
    folder.mkdir()
    (folder / "SKILL.md").write_text(
        f"---\nname: triage\n---\n\n{ARTICLE}",
        encoding="utf-8",
    )
    [skill] = client.post("/api/skills/load", json={"path": str(tmp_path)}).json()["skills"]
    assert skill["name"] == "triage" and lib.units() == []  # loading changes nothing
    request = {k: skill[k] for k in ("files", "location", "folder")}
    data = client.post("/api/skills/learn", json=request).json()
    assert data["document"]["kind"] == "skill"
    [unit] = data["formed"]
    assert unit["source"] == "skill:triage" and unit["status"] == "admitted"
    assert "not yet observed" in data["decisions"][0]["reason"]
    assert unit["evidence"][0]["document"]["source"] == skill["location"]
    whole = client.post("/api/skills/learn", json={**request, "whole": True, "maintain": False})
    assert [u["source"].split(":")[0] for u in whole.json()["formed"]] == ["skill", "skills"]


def test_unloadable_skills_are_refused(reading_client, tmp_path):
    _, client = reading_client
    assert client.post("/api/skills/load", json={"path": str(tmp_path)}).status_code == 422
    assert client.post("/api/skills/load", json={"kind": "file"}).status_code == 422
    bad = {"kind": "url", "url": "ftp://example.org/SKILL.md"}
    assert client.post("/api/skills/load", json=bad).status_code == 422
    empty = {"files": {}, "location": "x"}
    assert client.post("/api/skills/learn", json=empty).status_code == 422


# --- settings ---------------------------------------------------------------------------------


def _settings_app(tmp_path, monkeypatch):
    from agentexp.settings import Settings, key_status

    for name in key_status():  # keys the page sets are restored after the test
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    built = []

    def factory(settings, reindex):
        from agentexp.settings import default_factory

        monkeypatch.setattr("agentexp.settings.build_llm", lambda s: Model(model))
        lib, llm = default_factory(settings, reindex)
        built.append((settings, reindex))
        return lib, llm

    first = str(tmp_path / "first.db")
    lib = ExperienceLibrary.open(first)
    settings = Settings(db=first, llm_provider="deepseek").opened()
    app = create_app(
        lib,
        Model(model),
        provider="deepseek",
        settings=settings,
        factory=factory,
        config_file=tmp_path / "settings.yaml",
    )
    return TestClient(app), built, first


def test_settings_are_shown_without_key_values(tmp_path, monkeypatch):
    c, _, first = _settings_app(tmp_path, monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret")
    data = c.get("/api/settings").json()
    assert data["editable"] and data["settings"]["db"] == first and data["db_exists"]
    assert data["keys"]["OPENAI_API_KEY"] is True and data["keys"]["DEEPSEEK_API_KEY"] is False
    assert "sk-secret" not in json.dumps(data)
    assert data["llm_providers"]["deepseek"] == "DEEPSEEK_API_KEY"


def test_saving_settings_switches_the_library_and_persists_them(tmp_path, monkeypatch):
    c, built, first = _settings_app(tmp_path, monkeypatch)
    c.post("/api/seed", json={})
    assert c.get("/api/status").json()["stats"]["units"]
    second = str(tmp_path / "second.db")
    body = c.get("/api/settings").json()["settings"] | {"db": second, "llm_model": "deepseek-chat"}
    res = c.post(
        "/api/settings",
        json={
            "settings": body,
            "api_keys": {"DEEPSEEK_API_KEY": "sk-new", "TAVILY_API_KEY": "tvly-new"},
        },
    )
    assert res.status_code == 200, res.text
    data = res.json()
    assert data["settings"]["recent"][:2] == [second, first]
    assert data["keys"]["DEEPSEEK_API_KEY"] is True and data["keys"]["TAVILY_API_KEY"] is True
    assert "sk-new" not in res.text and "tvly-new" not in res.text
    saved = yaml.safe_load((tmp_path / "settings.yaml").read_text(encoding="utf-8"))
    assert saved["db"] == second and saved["llm"]["model"] == "deepseek-chat"
    assert "sk-new" not in json.dumps(saved) and "sk-new" not in (tmp_path / "settings.yaml").read_text()
    assert data["keys_saved_to"] == str((tmp_path / ".env").resolve())
    env_text = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "DEEPSEEK_API_KEY=sk-new\n" in env_text and "TAVILY_API_KEY=tvly-new\n" in env_text
    assert not c.get("/api/status").json()["stats"]["units"].get("admitted")  # the new, empty one
    assert built[-1][0].db == second


def test_selection_limits_are_validated_saved_and_shared_by_libraries(tmp_path, monkeypatch):
    c, built, first = _settings_app(tmp_path, monkeypatch)
    monkeypatch.setattr("agentexp.web.app.build_search", lambda _: FakeSearch())
    body = c.get("/api/settings").json()["settings"]
    for invalid in (
        {"selection_max_units": 0}, {"selection_max_candidates": 101},
        {"selection_max_chars": -1}, {"selection_max_chars": 1.5},
        {"selection_max_candidates": 3, "selection_max_units": 4},
    ):
        assert c.post("/api/settings", json={"settings": body | invalid}).status_code == 422
    assert not built
    body.update(
        selection_max_candidates=11, selection_max_units=4, selection_max_chars=2345,
        library_dir=str(tmp_path), embedder_provider="bm25",
        libraries=[
            {"id": "default", "name": "first", "path": first},
            {"id": "other", "name": "second", "path": str(tmp_path / "second.db")},
        ],
    )
    res = c.post("/api/settings", json={"settings": body})
    assert res.status_code == 200, res.text
    saved = yaml.safe_load((tmp_path / "settings.yaml").read_text(encoding="utf-8"))
    assert saved["selection"] == {"max_candidates": 11, "max_units": 4, "max_chars": 2345}
    for ids in (["default"], ["other", "default"]):
        data = c.post("/api/compare", json={"task": TASK, "library_ids": ids}).json()
        limits = data["right"]["trace"]["selection"]
        assert {k: limits[k] for k in saved["selection"]} == saved["selection"]


def test_settings_refuse_unknown_variables_and_missing_folders(tmp_path, monkeypatch):
    c, _, _ = _settings_app(tmp_path, monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    body = c.get("/api/settings").json()["settings"]
    res = c.post("/api/settings", json={"settings": body, "api_keys": {"PATH": "/evil"}})
    assert res.status_code == 422 and "PATH" in res.json()["detail"]["message"]
    missing = body | {"db": str(tmp_path / "nope" / "x.db")}
    res = c.post("/api/settings", json={"settings": missing})
    assert res.status_code == 422 and res.json()["detail"]["code"] == "db"


def test_a_different_embedder_asks_before_reindexing(tmp_path, monkeypatch):
    from helpers import FakeEmbedder

    c, built, first = _settings_app(tmp_path, monkeypatch)
    c.post("/api/seed", json={})

    def other(spec):
        return FakeEmbedder(name="other")

    monkeypatch.setattr("agentexp.llm.specs.embedder_from_spec", other)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    body = c.get("/api/settings").json()["settings"] | {"embedder_provider": "openai"}
    res = c.post("/api/settings", json={"settings": body})
    assert res.status_code == 422 and res.json()["detail"]["code"] == "embedder_mismatch"
    res = c.post("/api/settings", json={"settings": body, "reindex": True})
    assert res.status_code == 200 and built[-1][1] is True
    assert c.get("/api/status").json()["embedder"] == "other"


def test_testing_the_model_reports_errors_instead_of_failing(tmp_path, monkeypatch):
    c, _, _ = _settings_app(tmp_path, monkeypatch)
    body = c.get("/api/settings").json()["settings"]
    monkeypatch.setattr("agentexp.web.app.build_llm", lambda s: Model(lambda p: "OK"))
    assert c.post("/api/settings/test", json={"settings": body}).json()["reply"] == "OK"

    def broken(prompt):
        raise RuntimeError("401 Incorrect API key provided: sk-typo-123")

    monkeypatch.setattr("agentexp.web.app.build_llm", lambda s: ScriptedLLM(broken))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-original-good")
    keys = {"DEEPSEEK_API_KEY": "sk-typo-123"}
    data = c.post("/api/settings/test", json={"settings": body, "api_keys": keys}).json()
    assert not data["ok"] and "401" in data["error"] and "sk-typo-123" not in data["error"]
    assert os.environ.get("DEEPSEEK_API_KEY") == "sk-original-good"


def test_an_embedded_app_has_read_only_settings(client):
    data = client.get("/api/settings").json()
    assert not data["editable"] and data["settings"]["llm_provider"] == "scripted"
    res = client.post("/api/settings", json={"settings": data["settings"]})
    assert res.status_code == 403


def test_a_missing_key_is_named_before_any_client_is_built(tmp_path, monkeypatch):
    from agentexp.settings import Settings, SettingsError, default_factory

    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(SettingsError, match="DEEPSEEK_API_KEY") as caught:
        default_factory(Settings(db=str(tmp_path / "x.db"), llm_provider="deepseek"))
    assert caught.value.code == "llm_key"
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    with pytest.raises(SettingsError, match="DASHSCOPE_API_KEY"):
        default_factory(
            Settings(db=str(tmp_path / "x.db"), llm_provider="deepseek", embedder_provider="aliyun")
        )


# --- web search ------------------------------------------------------------------------------


def test_without_web_search_compare_is_refused(lib):
    unsearched = TestClient(create_app(lib, Model(model), provider="scripted"))
    assert unsearched.get("/api/status").json()["search"] is None
    res = unsearched.post("/api/compare", json={"task": TASK})
    assert res.status_code == 422 and res.json()["detail"]["code"] == "search_key"
    assert lib.store.list_usage() == []


def test_compare_runs_one_shared_web_search_for_both_sides(seeded, lib, search):
    before = len(lib.store.list_usage())
    data = seeded.post("/api/compare", json={"task": TASK}).json()
    assert data["left"]["output"] == BAD_WEB and data["right"]["output"] == GOOD_WEB
    assert "web" not in data
    shared = data["search"]
    assert shared["provider"] == "fake" and shared["error"] is None
    assert shared["results"][0]["url"] == "https://pypi.org/project/PyYAML/"
    assert shared["cost"]["search_calls"] == 1
    assert search.queries == [(TASK, 5)]
    # Only one library consultation recorded; no unit changed.
    assert len(lib.store.list_usage()) == before + 1
    assert seeded.get("/api/status").json()["search"] == "fake"
    assert seeded.get("/api/settings").json()["settings"]["search_provider"] == "fake"
    # Reopening the session preserves the shared search results.
    turn = seeded.get(f"/api/sessions/{data['session_id']}").json()["turns"][0]
    assert turn["data"]["search"]["results"][0]["url"] == "https://pypi.org/project/PyYAML/"
    assert seeded.post("/api/judge", json={"compare_id": data["id"], "side": "web", "success": True}).status_code == 422


def test_learning_records_shared_search_step_on_stored_trajectories(seeded, lib):
    cid = seeded.post("/api/compare", json={"task": TASK}).json()["id"]
    seeded.post("/api/judge", json={"compare_id": cid, "side": "left", "auto": True})
    seeded.post("/api/judge", json={"compare_id": cid, "side": "right", "auto": True})
    known = {t.id for t in lib.store.list_trajectories()}
    learned = seeded.post("/api/learn", json={"compare_id": cid}).json()
    assert learned["formed"]
    stored = [t for t in lib.store.list_trajectories() if t.id not in known]
    assert len(stored) == 2
    for traj in stored:
        assert [s.action.split(":", 1)[0] for s in traj.steps] == ["search", "answer"]
        assert "https://pypi.org/project/PyYAML/" in traj.steps[0].observation
    assert lib.store.list_usage()[-1].outcome == "success"


def test_a_failed_search_stops_before_consulting_or_calling_the_model(lib):
    calls = []

    def counting(prompt):
        calls.append(prompt)
        return model(prompt)

    c = TestClient(
        create_app(
            lib, Model(counting), provider="scripted", search=FakeSearch(error="tavily: HTTP 401")
        )
    )
    c.post("/api/seed")
    before_usage = len(lib.store.list_usage())
    before_calls = len(calls)
    res = c.post("/api/compare", json={"task": TASK})
    assert res.status_code == 502 and "HTTP 401" in res.json()["detail"]
    assert len(lib.store.list_usage()) == before_usage
    assert len(calls) == before_calls


def test_web_search_is_required_and_configured_from_the_settings_page(tmp_path, monkeypatch):
    c, _, _ = _settings_app(tmp_path, monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-test")
    data = c.get("/api/settings").json()
    assert data["search_providers"] == {"tavily": "TAVILY_API_KEY"}
    assert data["settings"]["search_provider"] == "tavily"
    assert data["keys"]["TAVILY_API_KEY"] is False
    body = data["settings"] | {"search_max_results": 3}
    res = c.post("/api/settings", json={"settings": body})
    assert res.status_code == 422 and res.json()["detail"]["code"] == "search_key"
    res = c.post(
        "/api/settings",
        json={"settings": body, "api_keys": {"TAVILY_API_KEY": "tvly-new"}},
    )
    assert res.status_code == 200, res.text
    assert "tvly-new" not in res.text
    assert c.get("/api/status").json()["search"] == "tavily"
    saved = yaml.safe_load((tmp_path / "settings.yaml").read_text(encoding="utf-8"))
    assert saved["search"] == {"provider": "tavily", "max_results": 3}
    assert "tvly-new" not in (tmp_path / "settings.yaml").read_text(encoding="utf-8")


# --- projects and sessions ---------------------------------------------------------------------


def test_sessions_are_stored_by_project_and_resume_after_a_reload(seeded, lib):
    project = seeded.post("/api/projects", json={"name": "inventory"}).json()
    data = seeded.post("/api/compare", json={"task": TASK, "project": project["id"]}).json()
    sid, cid = data["session_id"], data["id"]
    assert data["project"] == project["id"]
    assert lib.store.get_usage(lib.store.list_usage()[-1].id).project == project["id"]

    # Another turn in the same session keeps its project, whatever the page sends.
    again = seeded.post("/api/compare", json={"task": TASK, "session_id": sid}).json()
    assert again["session_id"] == sid and again["project"] == project["id"]
    loose = seeded.post("/api/compare", json={"task": TASK}).json()
    assert loose["project"] is None and loose["session_id"] != sid

    assert [s["id"] for s in seeded.get(f"/api/sessions?project={project['id']}").json()] == [sid]
    assert [s["id"] for s in seeded.get("/api/sessions?project=none").json()] == [
        loose["session_id"]
    ]

    # A fresh app over the same library: judging and learning work from the stored turn.
    fresh = TestClient(create_app(lib, Model(model), provider="scripted", search=FakeSearch()))
    stored = fresh.get(f"/api/sessions/{sid}").json()
    assert [t["id"] for t in stored["turns"]] == [cid, again["id"]]
    assert stored["turns"][0]["data"]["right"]["guidance"]["items"]
    assert "answers" not in stored["turns"][0]
    judged = fresh.post("/api/judge", json={"compare_id": cid, "session_id": sid,
                                            "side": "right", "success": True})
    assert judged.status_code == 200
    learned = fresh.post("/api/learn", json={"compare_id": cid, "session_id": sid}).json()
    assert learned["formed"]
    assert {lib.get(u["id"]).project for u in learned["formed"]} == {project["id"]}
    turn = fresh.get(f"/api/sessions/{sid}").json()["turns"][0]
    assert turn["judgements"]["right"]["success"] and turn["learned"]["formed"]
    assert fresh.post("/api/learn", json={"compare_id": cid}).status_code == 409


def test_supplied_guidance_says_whose_experience_it_is(seeded, lib):
    project = seeded.post("/api/projects", json={"name": "inventory"}).json()
    data = seeded.post("/api/compare", json={"task": TASK, "project": project["id"]}).json()
    assert {i["scope"] for i in data["right"]["guidance"]["items"]} == {"general"}


def test_units_show_and_filter_by_level(seeded, lib):
    units = seeded.get("/api/units?status=admitted").json()["units"]
    assert units and {u["level"] for u in units} == {1}
    raised = lib.get(units[0]["id"]).model_copy(update={"level": 2})
    lib.store.put_unit(raised)
    assert [u["id"] for u in seeded.get("/api/units?level=2").json()["units"]] == [raised.id]
    ones = seeded.get("/api/units?level=1").json()
    assert raised.id not in {u["id"] for u in ones["units"]}
    assert ones["total"] == len(seeded.get("/api/units").json()["units"]) - 1
    assert seeded.get(f"/api/units/{raised.id}").json()["unit"]["level"] == 2
    assert seeded.get("/api/units?level=0").status_code == 422


def test_units_are_filtered_and_rescoped_by_project(seeded, lib):
    project = seeded.post("/api/projects", json={"name": "inventory"}).json()
    unit_id = seeded.get("/api/units?status=admitted").json()["units"][0]["id"]
    summary = seeded.patch(f"/api/units/{unit_id}/project",
                           json={"project": project["id"]}).json()
    assert summary["project"] == project["id"]
    assert [u["id"] for u in seeded.get(f"/api/units?project={project['id']}").json()["units"]] == [
        unit_id
    ]
    assert unit_id not in {u["id"] for u in seeded.get("/api/units?project=general").json()["units"]}
    xp_all = seeded.get("/api/experience").json()
    proj_row = next(r for r in xp_all["by_project"] if r["project"] == project["id"])
    assert proj_row["name"] == "inventory" and proj_row["total"] == 1
    assert seeded.get(f"/api/experience?project={project['id']}").json()["overview"]["total"] == 1
    assert seeded.get("/api/projects").json()[0]["units"] == 1
    history = seeded.get(f"/api/units/{unit_id}").json()["history"]
    assert history[-1]["operation"] == "rescope"
    assert seeded.patch(f"/api/units/{unit_id}/project",
                        json={"project": "proj_missing"}).status_code == 404


def test_deleting_a_project_keeps_its_sessions_and_experience(seeded, lib):
    project = seeded.post("/api/projects", json={"name": "inventory"}).json()
    sid = seeded.post("/api/compare", json={"task": TASK, "project": project["id"]}).json()[
        "session_id"
    ]
    unit_id = seeded.get("/api/units").json()["units"][0]["id"]
    seeded.patch(f"/api/units/{unit_id}/project", json={"project": project["id"]})
    renamed = seeded.patch(f"/api/projects/{project['id']}", json={"name": "inv"}).json()
    assert renamed["name"] == "inv" and renamed["sessions"] == 1
    assert seeded.delete(f"/api/projects/{project['id']}").status_code == 200
    assert seeded.get("/api/projects").json() == []
    assert seeded.get(f"/api/sessions/{sid}").json()["project"] is None
    assert lib.get(unit_id).project is None


def test_unit_filters_refuse_unknown_values(client):
    assert client.get("/api/units?status=admited").status_code == 422
    assert client.get("/api/units?form=lesson").status_code == 422
    assert client.get("/api/units?status=admitted&form=semantic").status_code == 200


def test_project_names_stay_unique(client):
    first = client.post("/api/projects", json={"name": "inventory"}).json()
    other = client.post("/api/projects", json={"name": "billing"}).json()
    assert client.post("/api/projects", json={"name": " inventory "}).status_code == 422
    assert client.patch(f"/api/projects/{other['id']}", json={"name": "inventory"}).status_code == 422
    # Keeping one's own name is not a clash.
    assert client.patch(f"/api/projects/{first['id']}", json={"name": "inventory"}).status_code == 200


def test_sessions_are_created_renamed_moved_and_deleted(client):
    project = client.post("/api/projects", json={"name": "inventory"}).json()
    sess = client.post("/api/sessions", json={"project": project["id"], "title": "draft"}).json()
    moved = client.patch(f"/api/sessions/{sess['id']}",
                         json={"title": "renamed", "move": True, "project": None}).json()
    assert moved["title"] == "renamed" and moved["project"] is None
    assert client.post("/api/sessions", json={"project": "proj_missing"}).status_code == 404
    assert client.delete(f"/api/sessions/{sess['id']}").status_code == 200
    assert client.get(f"/api/sessions/{sess['id']}").status_code == 404


def test_imports_can_be_scoped_to_a_project(client, lib, reading_client):
    project = client.post("/api/projects", json={"name": "inventory"}).json()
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
    data = client.post("/api/trajectories", json={"content": json.dumps(trajectory),
                                                  "project": project["id"]}).json()
    assert lib.store.get_trajectory(data["trajectory_id"]).project == project["id"]
    assert {lib.get(u["id"]).project for u in data["formed"]} == {project["id"]}

    reader, rclient = reading_client
    other = rclient.post("/api/projects", json={"name": "docs"}).json()
    read = rclient.post("/api/documents", json={"text": ARTICLE, "project": other["id"]}).json()
    assert {reader.get(u["id"]).project for u in read["formed"]} == {other["id"]}
    assert rclient.post("/api/documents", json={"text": ARTICLE,
                                                "project": "proj_missing"}).status_code == 404


def test_reading_reports_progress_while_it_runs(reading_client, monkeypatch):
    _, client = reading_client
    seen = []
    original = ExperienceLibrary.learn_from_document

    def spy(self, document, **kwargs):
        report = kwargs["progress"]

        def record(stage, done=0, total=0):
            report(stage, done, total)
            seen.append(client.get("/api/progress/p1").json())

        return original(self, document, **{**kwargs, "progress": record})

    monkeypatch.setattr(ExperienceLibrary, "learn_from_document", spy)
    res = client.post("/api/documents", json={"text": ARTICLE, "progress_id": "p1"})
    assert res.status_code == 200
    assert seen[0] == {"stage": "read", "done": 0, "total": 1}
    assert {"stage": "read", "done": 1, "total": 1} in seen
    assert seen[-1]["stage"] == "review" and seen[-1]["done"] == seen[-1]["total"] > 0
    assert client.get("/api/progress/p1").json()["stage"] is None


def test_the_applied_line_is_split_off_the_answer():
    assert split_applied("Do X.\n\nExperience applied: 2, 1, 2") == ("Do X.", [1, 2])
    assert split_applied("Do X.\n**Experience applied:** none") == ("Do X.", [])
    assert split_applied("Do X.") == ("Do X.", None)


def staged_model(prompt: str) -> str:
    system = getattr(_local, "system", None) or ""
    if prompt.startswith("Plan experience retrieval"):
        return json.dumps({
            "decisions": [
                {
                    "decision": "which dependency is missing",
                    "query": "missing third-party dependency ModuleNotFoundError",
                },
                {
                    "decision": "how to install it",
                    "query": "install declared dependencies pyproject.toml requirements",
                },
            ]
        })
    if prompt.startswith("Before the task below is answered"):
        return json.dumps({"points": ["which dependency is missing", "how to install it"]})
    if prompt.startswith("Check a draft answer"):
        assert "Web search results" in system
        return GOOD_WEB + " Then rerun the tests.\nExperience applied: 1"
    if "Experience from earlier tasks" in system:
        assert "Web search results" in system
        return BAD_WEB + "\nExperience applied: none"
    assert "Web search results" in system
    return BAD_WEB


def test_staged_compare_searches_by_decision_points_and_checks_the_draft(lib):
    llm = Model(staged_model)
    client = TestClient(create_app(lib, llm, provider="scripted", search=FakeSearch()))
    assert client.post("/api/seed").json()["formed"] > 0
    data = client.post("/api/compare", json={"task": TASK, "staged": True}).json()
    right = data["right"]
    assert right["staged"] and right["points"] == [
        "which dependency is missing", "how to install it"
    ]
    assert right["revised"] is True and right["output"].startswith(GOOD_WEB)
    assert "Experience applied" not in right["output"]
    first = right["guidance"]["items"][0]["unit_id"]
    assert right["applied"] == [first]
    assert data["left"]["output"] == BAD_WEB
    # The analysis and the check are counted in the answer's cost.
    assert right["cost"]["llm_calls"] >= 3
    cid = data["id"]
    client.post("/api/judge", json={"compare_id": cid, "side": "right", "success": True})
    event = lib.store.list_usage()[-1]
    assert event.applied == [first] and len(event.supplied) >= 1


def test_a_failed_analysis_searches_by_the_task_and_no_change_keeps_the_draft():
    def reply(prompt: str) -> str:
        if prompt.startswith("Before the task below is answered"):
            return "not json"
        if prompt.startswith("Check a draft answer"):
            return "NO CHANGES"
        return GOOD + "\nExperience applied: 1"

    agent = AnswerAgent(Model(reply))
    points, _ = agent.analyze(TASK)
    assert points == []
    qplan, _ = agent.plan_queries(TASK)
    assert qplan.decisions == [] and qplan.points == [] and qplan.queries == []
    answer = agent.answer_checked(TASK, "Experience from earlier tasks.\n[1] lesson")
    assert answer.output == GOOD and answer.applied == [1] and answer.revised is False


def test_query_plan_bridges_terminology_for_retrieval(lib):
    from agentexp.model import Conditions, ExperienceUnit, Lesson
    from agentexp.organization import index_unit
    from agentexp.utilization.context import Query
    from agentexp.utilization.retrieval import Retriever

    unit = ExperienceUnit(
        title="用MARL优化LLM协作时的要素定义与损失设计",
        goal="智能体强化学习协作要素与奖励损失设计",
        guidance=Lesson(text="定义智能体联合状态与协同奖励以优化LLM协作策略。"),
        conditions=Conditions(when="用智能体强化学习（MARL）优化LLM协作时"),
        status="admitted",
    )
    lib.store.put_unit(unit)
    index_unit(lib.store, None, unit)

    retriever = Retriever(lib.store, None)
    # Colloquial query ("agent的RL训练") shares no lexical tokens with "智能体强化学习 / MARL".
    raw_hits = [c.unit.id for c in retriever.retrieve(Query(task="如何做agent的RL训练"))]
    assert unit.id not in raw_hits

    # Planned experience queries bridge "agent RL" -> "智能体 强化学习 MARL" while keeping clean decisions.
    planned_hits = [
        c.unit.id
        for c in retriever.retrieve(
            Query(
                task="如何做agent的RL训练",
                points=["智能体RL中如何设计协作范式？"],
                queries=["智能体 强化学习 MARL 协作 奖励 损失设计"],
            )
        )
    ]
    assert unit.id in planned_hits


def test_long_decision_points_are_cut_at_a_word_not_dropped():
    long = "whether the migration " + "runs before the new code ships " * 10
    agent = AnswerAgent(Model([json.dumps({"points": [long, "short one", "  "]})]))
    points, _ = agent.analyze(TASK, max_chars=60)
    assert len(points) == 2 and len(points[0]) <= 60 and points[1] == "short one"
    assert long.startswith(points[0]) and not points[0].endswith(" ")


def test_batch_documents_endpoint_uses_settings_concurrency(tmp_path):
    import time

    from test_documents import ARTICLE, reader

    from agentexp.settings import Settings

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "a.md").write_text(ARTICLE, encoding="utf-8")
    (docs / "b.txt").write_text(
        "Read the project's dependency list before changing any code.", encoding="utf-8"
    )

    llm = reader()
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    app = create_app(lib, llm, settings=Settings(db=":memory:", llm_max_concurrency=3))
    client = TestClient(app)

    bad = client.post("/api/documents/batch", json={"path": str(tmp_path / "missing")})
    assert bad.status_code == 422

    start = client.post(
        "/api/documents/batch",
        json={"path": str(docs), "review": True, "maintain": True},
    )
    assert start.status_code == 200
    job = start.json()
    assert job["id"].startswith("batch")
    assert job["max_concurrency"] == 3
    assert job["files_total"] == 2

    deadline = time.monotonic() + 10
    while job["status"] == "running" and time.monotonic() < deadline:
        time.sleep(0.05)
        job = client.get(f"/api/documents/batch/{job['id']}").json()

    assert job["status"] == "finished", job
    res = job["result"]
    assert res["total_files"] == 2 and res["succeeded"] == 2 and res["failed"] == 0
    assert res["max_concurrency"] == 3
    assert len(res["formed"]) >= 1
    assert all(u["review"] is not None for u in res["formed"])
    assert res["decisions"]
    assert client.get("/api/documents/batch/batch_missing").status_code == 404


def test_running_assessment_can_be_listed_and_cancelled(repair_trajectory):
    import json
    import threading
    import time

    from helpers import env_check_lesson
    from test_review import REVIEW

    from agentexp.settings import Settings

    first_done = threading.Event()
    second_started = threading.Event()
    release_second = threading.Event()
    calls = 0
    calls_lock = threading.Lock()

    def reply(_prompt: str) -> str:
        nonlocal calls
        with calls_lock:
            calls += 1
            idx = calls
        if idx >= 2:
            second_started.set()
            release_second.wait(timeout=5)
        return json.dumps(REVIEW)

    llm = ScriptedLLM(reply)
    lib = ExperienceLibrary.open(":memory:", llm=llm)
    lib.add_trajectory(repair_trajectory)
    units = [
        env_check_lesson(repair_trajectory.id).model_copy(update={"status": "admitted"})
        for _ in range(4)
    ]
    for u in units:
        lib.store.put_unit(u)

    app = create_app(lib, llm, settings=Settings(db=":memory:", llm_max_concurrency=1))
    client = TestClient(app)

    html = client.get("/").text
    assert 'id="q-stop"' in html

    job = client.post("/api/assess", json={"review": "missing"}).json()
    assert job["status"] == "running" and job["bulk"] is True and job["total"] == 4

    assert second_started.wait(timeout=5)
    first_done.set()

    active = client.get("/api/assess").json()["jobs"]
    assert [j["id"] for j in active] == [job["id"]]

    cancelled = client.post(f"/api/assess/{job['id']}/cancel").json()
    assert cancelled["status"] == "cancelled"
    assert cancelled["result"]["review"]["reviewed"] == 1
    assert client.get("/api/assess").json()["jobs"] == []

    release_second.set()
    time.sleep(0.1)

    polled = client.get(f"/api/assess/{job['id']}").json()
    assert polled["status"] == "cancelled"
    assert polled["result"]["review"]["reviewed"] == 1
    assert calls == 2  # units 3 and 4 were never started
    assert client.get("/api/quality").json()["reviews"]["reviewed"] == 1
    assert client.post("/api/assess/assess_missing/cancel").status_code == 404



def test_experience_prompt_keeps_decision_points_out_of_the_answer_form():
    task = "Use exactly the two headings Option A and Option B."
    llm = ScriptedLLM(["Option A\nOption B\nExperience applied: none", "NO CHANGES"])
    AnswerAgent(llm).answer_checked(task, "Questions this request turns on ...")
    answer, review = llm.calls
    assert task in answer.prompt and task in review.prompt
    for prompt in (answer.system, review.prompt):
        assert "Do not copy the internal checklist" in prompt
        assert "Follow the user's explicit formatting instructions" in prompt
        assert "Never title or label" not in prompt


@pytest.mark.parametrize("tail, expected", [
    ("\nExperience applied: none", []), ("\nExperience applied: 2", [2]), ("", [1]),
])
def test_revision_replaces_draft_attribution_when_declared(tail, expected):
    llm = ScriptedLLM(["Draft\nExperience applied: 1", "Final" + tail])
    answer = AnswerAgent(llm).answer_checked(TASK, "[1] first\n[2] second")
    assert answer.revised and answer.applied == expected


def test_explicit_retired_adapter_is_rejected_before_saving(tmp_path, monkeypatch):
    client, built, _ = _settings_app(tmp_path, monkeypatch)
    settings = client.get("/api/settings").json()["settings"]
    path = tmp_path / "settings.yaml"
    path.write_text("adapter: direct\n", encoding="utf-8")
    bad = settings | {"adapter": "strategy_synthesis"}
    assert client.post("/api/settings", json={"settings": bad}).status_code == 422
    assert path.read_text(encoding="utf-8") == "adapter: direct\n"
    assert not built and client.get("/api/settings").json()["settings"] == settings


@pytest.mark.parametrize("change, status", [("delete", 404), ("switch", 409)])
def test_compare_cannot_recreate_or_move_a_session(change, status, tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    import agentexp.web.app as web_app

    entered, release = threading.Event(), threading.Event()

    def blocked(prompt):
        entered.set()
        assert release.wait(10)
        return GOOD

    a, b = ExperienceLibrary.open(":memory:"), ExperienceLibrary.open(":memory:")
    llm = ScriptedLLM(blocked)
    monkeypatch.setattr(web_app, "build_search", lambda settings: FakeSearch())
    client = TestClient(create_app(
        a, llm, search=FakeSearch(), factory=lambda settings, reindex: (b, llm),
        config_file=tmp_path / "settings.yaml",
    ))
    sid = client.post("/api/sessions", json={"title": "Original"}).json()["id"]
    url = f"/api/sessions/{sid}"
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(client.post, "/api/compare", json={"task": TASK, "session_id": sid})
        try:
            assert entered.wait(10)
            if change == "delete":
                assert client.delete(url).status_code == 200
            else:
                settings = client.get("/api/settings").json()["settings"]
                settings.update(db=str(tmp_path / "b.db"), search_provider="tavily")
                assert client.post("/api/settings", json={"settings": settings}).status_code == 200
        finally:
            release.set()
        assert future.result().status_code == status
    assert client.get(url).status_code == 404
    assert b.store.list_sessions() == []
    b.close()
    if change == "delete":
        a.close()
