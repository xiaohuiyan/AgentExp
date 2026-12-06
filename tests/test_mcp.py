import asyncio
import json

from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import ExperienceLibrary
from agentexp.integrations.mcp_server import ExperienceTools, create_server
from agentexp.llm import ScriptedLLM

FAILURE = {
    "action": "run: pytest",
    "observation": "ModuleNotFoundError: No module named 'yaml'",
    "error": "ModuleNotFoundError: No module named 'yaml'",
}


def record_repair(tools: ExperienceTools, repair_trajectory) -> dict:
    return tools.record_trajectory(
        task=repair_trajectory.task,
        steps=[s.model_dump() for s in repair_trajectory.steps],
        outcome="success",
        feedback="12 passed",
        feedback_source="verifier",
        task_family="python-test-repair",
    )


def test_record_trajectory_forms_and_admits(repair_trajectory):
    tools = ExperienceTools(ExperienceLibrary.open(":memory:"))
    result = record_repair(tools, repair_trajectory)
    assert result["candidates"] and result["maintenance"]["admit"] == len(result["candidates"])


def test_consult_then_feedback_round_trip(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    tools = ExperienceTools(lib)
    record_repair(tools, repair_trajectory)
    out = tools.consult(
        task="Fix the failing tests", recent_steps=[FAILURE], permissions=["read_env"]
    )
    assert out["decision"] == "use" and out["unit_ids"]
    assert "Experience from earlier tasks" in out["guidance"]
    fb = tools.feedback(out["usage_id"], outcome="success", applied=out["unit_ids"][:1])
    assert fb["applied"] == out["unit_ids"][:1]
    assert lib.utility(out["unit_ids"][0]).alpha == 2
    assert "error" in tools.feedback("usage_missing", outcome="success")
    bad_span = tools.propose("Check X.", "when Y", trajectory_id="traj_x", step_span=[1, 2, 3])
    assert "error" in bad_span


def test_propose_without_evidence_is_rejected_with_a_reason():
    tools = ExperienceTools(ExperienceLibrary.open(":memory:"))
    out = tools.propose(guidance="Always rerun tests twice.", when="flaky tests")
    assert out["decision"] == "reject" and "evidence" in out["reason"]


def test_propose_with_evidence_is_admitted(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    lib.add_trajectory(repair_trajectory)
    out = ExperienceTools(lib).propose(
        guidance="Read requirements.txt before installing anything.",
        when="a ModuleNotFoundError in a Python project",
        trajectory_id=repair_trajectory.id,
        step_span=[1, 3],
    )
    assert out["decision"] == "admit"


def test_propose_states_when_not_to_follow_as_exclusions(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    lib.add_trajectory(repair_trajectory)
    out = ExperienceTools(lib).propose(
        guidance="Read requirements.txt before installing anything.",
        when="a ModuleNotFoundError in a Python project",
        trajectory_id=repair_trajectory.id,
        step_span=[1, 3],
        not_when=["the module is vendored in the repository", " "],
    )
    [condition] = lib.get(out["unit_id"]).conditions.items
    assert condition.excludes and condition.describe().startswith("not when the module")


def test_show_reports_history_and_usage(repair_trajectory):
    tools = ExperienceTools(ExperienceLibrary.open(":memory:"))
    unit_id = record_repair(tools, repair_trajectory)["candidates"][0]
    shown = tools.show(unit_id)
    assert shown["unit"]["id"] == unit_id
    assert [h["operation"] for h in shown["history"]] == ["propose", "admit"]
    assert shown["usage"] == {"retrieved": 0, "selected": 0, "supplied": 0, "applied": 0}


def test_server_exposes_the_tools_over_mcp(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    server = create_server(lib)
    names = {t.name for t in asyncio.run(server.list_tools())}
    assert names == {
        "exp_consult",
        "exp_record_trajectory",
        "exp_feedback",
        "exp_propose",
        "exp_show",
    }
    result = asyncio.run(server.call_tool("exp_consult", {"task": "anything"}))
    assert not result.is_error


def test_consult_before_an_action_searches_by_that_action(monkeypatch):
    lib = ExperienceLibrary.open(":memory:")
    seen = []
    monkeypatch.setattr(
        lib, "_retriever", lambda *a, **k: type("R", (), {"retrieve": lambda _, q: seen.append(q) or []})()
    )
    ExperienceTools(lib).consult(task="Free disk space", next_action="rm -rf workspace")
    assert seen[0].next_action == "rm -rf workspace" and "rm -rf" in seen[0].focus_text()


def test_consult_and_record_in_a_project(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("shop-api")
    tools = ExperienceTools(lib)
    recorded = tools.record_trajectory(
        task=repair_trajectory.task,
        steps=[s.model_dump() for s in repair_trajectory.steps],
        outcome="success",
        feedback="12 passed",
        feedback_source="verifier",
        project="shop-api",
    )
    assert {lib.get(i).project for i in recorded["candidates"]} == {project.id}
    out = tools.consult(task="Fix the failing tests", recent_steps=[FAILURE],
                        permissions=["read_env"], project=project.id)
    assert lib.store.get_usage(out["usage_id"]).project == project.id


def test_consultations_of_an_episode_are_one_episode_and_take_its_outcome(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    tools = ExperienceTools(lib)
    record_repair(tools, repair_trajectory)
    first = tools.consult(
        task="Fix the failing tests",
        recent_steps=[FAILURE],
        permissions=["read_env"],
        executor="m",
        task_family="python-test-repair",
    )
    second = tools.consult(
        task="Fix the failing tests",
        recent_steps=[FAILURE],
        permissions=["read_env"],
        episode_id=first["episode_id"],
    )
    assert second["repeated_unit_ids"] == second["unit_ids"]
    tools.feedback(first["usage_id"], outcome="failure", applied=first["unit_ids"][:1])
    recorded = tools.record_trajectory(
        task="Fix the failing tests",
        steps=[FAILURE],
        outcome="unknown",
        episode_id=first["episode_id"],
    )
    assert recorded["linked_consultations"] == [first["usage_id"], second["usage_id"]]
    events = [lib.store.get_usage(i) for i in recorded["linked_consultations"]]
    assert [e.trajectory_id for e in events] == [recorded["trajectory_id"]] * 2
    assert events[0].outcome == "failure"  # an unknown record does not erase a reported one
    trajectory = lib.store.get_trajectory(recorded["trajectory_id"])
    assert (trajectory.task_family, trajectory.executor.model) == ("python-test-repair", "m")


def test_consult_checks_facts():
    lib = ExperienceLibrary.open(":memory:")
    seen = []
    original = lib.utilize
    lib.utilize = lambda *a, **k: seen.append(a[2]) or original(*a, **k)
    ExperienceTools(lib).consult(task="t", facts={"ci": True})
    assert seen[0].facts == {"ci": True}


def test_revise_is_offered_only_with_a_model():
    lib = ExperienceLibrary.open(":memory:", llm=ScriptedLLM(lambda _: "{}"))
    names = {t.name for t in asyncio.run(create_server(lib).list_tools())}
    assert "exp_revise" in names
    assert "error" in ExperienceTools(lib).revise("use_missing", "wrong")


def test_consult_supports_strategy_synthesis_adapter(store, repair_trajectory):
    admit(store, env_check_lesson(repair_trajectory.id))
    reply = json.dumps(
        {
            "assessment": "Missing yaml in current venv.",
            "steps": [{"action": "Check pyproject.toml before installing.", "basis": ["E1"]}],
            "contingencies": [
                {"when": "offline", "action": "Use cached wheels.", "basis": ["context"]}
            ],
            "constraints": ["Do not modify unrelated dependencies."],
        }
    )
    lib = ExperienceLibrary(store, llm=ScriptedLLM([reply]), embedder=EMBEDDER)
    out = ExperienceTools(lib).consult(
        "Make the inventory tests pass",
        recent_steps=[{"action": "pytest", "error": "ModuleNotFoundError: No module named 'yaml'"}],
        permissions=["read_env"],
        adapter="strategy_synthesis",
    )
    assert out["adapter"] == "strategy_synthesis"
    assert out["strategy"] is not None
    assert out["strategy"]["steps"][0]["basis"] == ["[1]"]
    assert "Synthesized strategy for the current situation" in out["guidance"]
