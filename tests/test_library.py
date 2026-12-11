"""End-to-end tests on the survey's running example."""

import json

from agentexp import Context, ExperienceLibrary, Step, Trajectory
from agentexp.formation import CorrectiveFormer, PrecedentFormer, ProcedureFormer
from agentexp.llm import ScriptedLLM
from agentexp.utilization import ErrorTrigger, Judge

NEW_FAILURE = [
    Step(
        action="run: pytest",
        observation="ModuleNotFoundError: No module named 'yaml'",
        error="ModuleNotFoundError: No module named 'yaml'",
    )
]
READ_ONLY = Context(permissions=["read_env"], executor="claude-sonnet-5-5")

INSTALL_PROCEDURE = json.dumps(
    {
        "goal": "Restore declared Python dependencies",
        "name": "restore_missing_dependency",
        "description": "Install declared dependencies after ModuleNotFoundError.",
        "steps": ["Check that {module} is declared", "pip install -r requirements.txt", "Rerun"],
        "params": {"module": "the missing module"},
        "analysis": "A declared dependency is missing from the active environment, causing import errors.",
        "decision_guide": "Verify the module is declared before installing so ad-hoc packages are not added unnecessarily.",
        "when": "ModuleNotFoundError for a declared dependency",
        "conditions": [
            {
                "kind": "permission",
                "statement": "may modify the environment",
                "key": "permission:write_env",
            }
        ],
        "evidence_span": [0, 4],
    }
)


def make_library(**kw) -> ExperienceLibrary:
    return ExperienceLibrary.open(":memory:", **kw)


def test_candidates_are_not_supplied_before_maintenance(repair_trajectory):
    lib = make_library()
    result = lib.form(repair_trajectory)
    assert result.units and all(u.status == "candidate" for u in result.units)
    assert lib.utilize("Fix the failing tests", NEW_FAILURE).decision == "none"


def test_read_only_agent_gets_diagnosis_but_not_installation(repair_trajectory):
    lib = make_library(
        formers=[
            PrecedentFormer(),
            CorrectiveFormer(),
            ProcedureFormer(ScriptedLLM([INSTALL_PROCEDURE])),
        ]
    )
    lib.form(repair_trajectory)
    plan = lib.maintain()
    assert {d.operation for d in plan.decisions} == {"admit"}
    units_before = len(lib.units())

    guidance = lib.utilize("Fix the failing tests of the inventory service", NEW_FAILURE, READ_ONLY)
    assert guidance.decision == "use"
    forms = {item.form for item in guidance.items}
    assert "procedural" not in forms
    assert any("pip install -r requirements.txt" in item.text for item in guidance.items)
    assert "Experience from earlier tasks" in guidance.render()
    assert len(lib.units()) == units_before  # utilization never writes units

    event = lib.store.get_usage(guidance.usage_id)
    assert set(event.supplied) <= set(event.selected) <= set(event.retrieved)
    assert event.applied is None
    assert event.versions == {i.unit_id: lib.get(i.unit_id).version for i in guidance.items}
    assert event.supplied_text == {}
    install = next(u for u in lib.units() if u.form == "procedural")
    assert install.id in event.retrieved and install.id not in event.supplied


def test_judged_consultation_records_what_the_agent_read(repair_trajectory):
    judge = Judge(
        ScriptedLLM(
            lambda prompt: json.dumps(
                {
                    "selected": [
                        {"ref": "E1", "guidance": "Check that yaml is declared and installed."}
                    ]
                }
            )
        )
    )
    lib = make_library(selector_options={"judge": judge, "max_units": 8})
    lib.form(repair_trajectory)
    lib.maintain()
    guidance = lib.utilize("Fix the failing tests of the inventory service", NEW_FAILURE)
    [item] = guidance.items
    assert item.text == "Check that yaml is declared and installed." and item.judged
    event = lib.store.get_usage(guidance.usage_id)
    assert event.supplied == [item.unit_id]
    assert event.versions == {item.unit_id: lib.get(item.unit_id).version}
    assert event.supplied_text == {item.unit_id: item.text}
    assert len(event.retrieved) > 1  # the rest stays visible as a selection loss


def test_assess_diagnoses_without_changing_the_library(repair_trajectory):
    lib = make_library()
    lib.form(repair_trajectory)
    lib.maintain()
    before = [u.model_dump() for u in lib.units()]
    report = lib.assess(queries=["Deploy the flask app to staging"])
    assert report.review_run is None and report.audit is None
    findings = report.findings
    unreachable = {f.unit_id for f in findings if f.kind == "unreachable"}
    assert unreachable == {u.id for u in lib.units(status="admitted")}
    # Without an LLM, the procedure former files a step list under its source task.
    [bound] = [f for f in findings if f.kind == "bound"]
    assert lib.get(bound.unit_id).form == "procedural"
    assert [u.model_dump() for u in lib.units()] == before


def test_recorded_outcomes_feed_utility_only_for_applied_units(repair_trajectory):
    lib = make_library()
    lib.form(repair_trajectory)
    lib.maintain()
    g = lib.utilize("Fix the failing tests", NEW_FAILURE)
    first = g.unit_ids()[0]
    lib.record_outcome(g.usage_id, outcome="success", applied=[first])
    assert lib.utility(first).alpha == 2
    assert lib.utility(g.unit_ids()[-1]).observations == (1 if g.unit_ids()[-1] == first else 0)


def test_trigger_gates_consultation():
    lib = make_library()
    g = lib.utilize("t", [Step(action="ls", observation="ok")], trigger=ErrorTrigger())
    assert g.decision == "not_triggered" and g.usage_id is None


def test_closed_loop_episode_forms_and_maintains(repair_trajectory):
    lib = make_library()
    with lib.episode(repair_trajectory.task, READ_ONLY, task_family="python-test-repair") as ep:
        ep.consult()
        for step in repair_trajectory.steps:
            ep.record(step)
        ep.finish("success", feedback=repair_trajectory.feedback)
    assert len(lib.store.list_trajectories()) == 1
    assert lib.units(status="admitted")

    frozen = make_library()
    with frozen.episode("t", mode="frozen") as ep:
        for step in repair_trajectory.steps:
            ep.record(step)
        ep.finish("success")
    assert frozen.units() == []


def test_episode_reports_applied_units_to_each_consultation(repair_trajectory):
    lib = make_library()
    lib.form(repair_trajectory)
    lib.maintain()
    with lib.episode("Fix the failing tests", mode="frozen") as ep:
        ep.record(NEW_FAILURE[0])
        g = ep.consult()
        ep.mark_applied(g.unit_ids()[:1])
        ep.finish("success")
    event = lib.store.get_usage(g.usage_id)
    assert event.applied == g.unit_ids()[:1] and event.outcome == "success"
    assert event.trajectory_id == ep.trajectory.id


def test_import_skills_and_stats(tmp_path):
    d = tmp_path / "lint"
    d.mkdir()
    (d / "SKILL.md").write_text(
        "---\nname: lint\ndescription: Use before committing Python code.\n---\n1. Run ruff.\n",
        encoding="utf-8",
    )
    lib = make_library()
    [skill] = lib.import_skills(tmp_path)
    lib.maintain()
    assert lib.get(skill.id).status == "admitted"
    assert lib.stats()["units"]["admitted"] == 1
    g = lib.utilize("Prepare a commit of Python code")
    assert g.unit_ids() == [skill.id]


def test_trajectory_reexport():
    assert Trajectory.__name__ == "Trajectory"


def test_library_refuses_a_different_embedder_until_reindexed(tmp_path, repair_trajectory):
    from helpers import FakeEmbedder

    path = tmp_path / "exp.db"
    lib = ExperienceLibrary.open(path)
    lib.form(repair_trajectory)
    lib.maintain()
    lib.close()
    import pytest

    with pytest.raises(ValueError, match="reindex"):
        ExperienceLibrary.open(path, embedder=FakeEmbedder(dim=64, name="fake64"))
    lib = ExperienceLibrary.open(path, embedder=FakeEmbedder(dim=64, name="fake64"), reindex=True)
    assert len(lib.store.keys(lib.units(status="admitted")[0].id)[0].vector) == 64
    assert lib.utilize("Fix the failing tests", NEW_FAILURE).decision == "use"


def test_offline_read_only_agent_is_not_given_the_installation_procedure(repair_trajectory):
    lib = make_library()
    lib.form(repair_trajectory)
    lib.maintain()
    g = lib.utilize("Fix the failing tests of the inventory service", NEW_FAILURE, READ_ONLY)
    assert g.decision == "use"
    assert "procedural" not in {item.form for item in g.items}
    fix = next(i for i in g.items if "pip install" in i.text and i.form == "semantic")
    assert fix.unmet == ["允许修改环境"]
    assert "Not met here: 允许修改环境" in g.render()


def test_comparison_history_stays_within_the_project_even_for_one_attempt_group(store):
    def attempt(project):
        return Trajectory(
            task="fix the import",
            steps=[Step(action="python app.py", observation="ok")],
            outcome="success",
            attempt_group="g1",
            project=project,
        )

    same, general, other, current = attempt("proj_a"), attempt(None), attempt("proj_b"), attempt(
        "proj_a"
    )
    for t in (same, general, other, current):
        store.put_trajectory(t)
    history = ExperienceLibrary(store)._comparable_history(current)
    assert {t.id for t in history} == {same.id, general.id}
