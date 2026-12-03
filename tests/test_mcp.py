import asyncio

from agentexp import ExperienceLibrary
from agentexp.integrations.mcp_server import ExperienceTools, create_server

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
