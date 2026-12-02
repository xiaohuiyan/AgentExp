"""Allocating shared experience to recipients (survey section 5.2.3): by role, by producer
model, and per-recipient blocks learned from use."""

import pytest
from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import ExperienceLibrary, Step, Trajectory
from agentexp.evaluation import EvalTask, compare_placement
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import Condition, Conditions, ExperienceUnit, Lesson, UsageEvent
from agentexp.utilization import AllocationPolicy, ApplicabilityChecker, Context, blocked_flag

QUERY = "tests fail at import time with ModuleNotFoundError"


def unit(**kw):
    base = ExperienceUnit(guidance=Lesson(text="Plan the fix first."), conditions=Conditions(when="w"))
    return base.model_copy(update=kw)


def test_role_conditions_are_checked_against_the_context():
    u = unit(
        conditions=Conditions(
            when="w", items=[Condition(kind="executor", statement="orchestrator", key="role:orchestrator")]
        )
    )
    status = lambda ctx: ApplicabilityChecker().check(u, ctx)[0].status  # noqa: E731
    assert status(Context(role="Orchestrator")) == "supported"
    assert status(Context(role="coder")) == "contradicted"
    assert status(Context()) == "unresolved"


def test_allocation_by_role_granularity_and_producer():
    policy = AllocationPolicy(
        roles={"orchestrator", "coder"},
        granularity={"orchestrator": {"task"}, "coder": {"subtask", "step"}},
        producers="family",
    )
    task_level = unit(granularity="task", producers=["claude-sonnet-5-5"])
    step_level = unit(granularity="step", producers=["gpt-5"])
    assert policy.exclusion(task_level, Context(role="orchestrator")) is None
    assert "do not go to role" in policy.exclusion(task_level, Context(role="coder"))
    assert "does not receive" in policy.exclusion(task_level, Context(role="reviewer"))
    assert policy.exclusion(task_level, Context(role="orchestrator", executor="claude-opus-5-5")) is None
    assert "formed from gpt-5" in policy.exclusion(step_level, Context(role="coder", executor="claude-opus-5-5"))
    same = AllocationPolicy(producers="same")
    assert same.exclusion(task_level, Context(executor="claude-opus-5-5")) is not None
    # Unknown producers or an unknown recipient are not grounds for exclusion.
    assert same.exclusion(unit(), Context(executor="claude-opus-5-5")) is None
    assert same.exclusion(task_level, Context()) is None


def test_formation_records_producers_and_absorption_merges_them(store, repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    formed = lib.form(repair_trajectory)
    assert formed.units and all(u.producers == ["claude-sonnet-5-5"] for u in formed.units)

    store.put_trajectory(repair_trajectory)
    kept = admit(store, env_check_lesson(repair_trajectory.id).model_copy(update={"producers": ["a"]}))
    second = repair_trajectory.model_copy(update={"id": "traj_second"})
    store.put_trajectory(second)
    store.put_unit(env_check_lesson(second.id).model_copy(update={"producers": ["b"]}), operation="propose")
    Maintainer(store, EMBEDDER).maintain()
    assert store.get_unit(kept.id).producers == ["a", "b"]


def test_consultations_record_the_role(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    lib.form(repair_trajectory)
    lib.maintain()
    g = lib.utilize(QUERY, [], Context(role="coder"))
    assert lib.store.get_usage(g.usage_id).role == "coder"


def uses(store, unit_id, role, with_ok, without_ok, n=10):
    for applied, ok in ((True, with_ok), (False, without_ok)):
        for i in range(n):
            store.put_usage(
                UsageEvent(
                    task="t",
                    role=role,
                    task_family="f",
                    supplied=[unit_id] if applied else [],
                    applied=[unit_id] if applied else [],
                    outcome="success" if i < ok else "failure",
                )
            )


def test_a_unit_without_gain_for_one_role_is_blocked_there_only(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    u = admit(store, env_check_lesson(repair_trajectory.id))
    uses(store, u.id, "orchestrator", with_ok=9, without_ok=2)
    uses(store, u.id, "coder", with_ok=2, without_ok=9)
    plan = Maintainer(store, EMBEDDER, policy=MaintenancePolicy(review_failures=False)).maintain()
    assert [(d.operation, d.patch) for d in plan.decisions] == [
        ("flag", {"flag": blocked_flag("role", "coder")})
    ]
    assert store.get_unit(u.id).status == "admitted"

    lib = ExperienceLibrary(store)
    assert u.id not in lib.utilize(QUERY, [], Context(role="coder")).unit_ids()
    assert u.id in lib.utilize(QUERY, [], Context(role="orchestrator")).unit_ids()


def test_per_recipient_blocking_can_be_turned_off(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    u = admit(store, env_check_lesson(repair_trajectory.id))
    uses(store, u.id, "orchestrator", with_ok=9, without_ok=2)
    uses(store, u.id, "coder", with_ok=2, without_ok=9)
    policy = MaintenancePolicy(review_failures=False, block_per_recipient=False)
    assert Maintainer(store, EMBEDDER, policy=policy).maintain().decisions == []


ERROR = "ModuleNotFoundError: No module named 'requests'"


def team(task, library):
    """An orchestrator plans, a coder fixes; only guidance that reaches the coder helps."""
    first = Step(action="run: pytest", observation=ERROR, error=ERROR)
    reached = {}
    for role in ("orchestrator", "coder"):
        g = library.utilize(task.task, [first], Context(role=role)) if library else None
        reached[role] = g is not None and not g.is_empty()
    return Trajectory(task=task.task, outcome="success" if reached["coder"] else "failure")


def test_placement_comparison(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    lib.form(repair_trajectory)
    lib.maintain()
    tasks = [EvalTask("Make the failing tests pass", id="t1"), EvalTask("Fix the import", id="t2")]
    report = compare_placement(
        team, lib, tasks, {"orchestrator_only": {"orchestrator"}, "coder_only": {"coder"}}
    )
    assert report.rates == {"none": 0.0, "all": 1.0, "orchestrator_only": 0.0, "coder_only": 1.0}
    assert report.against_none["coder_only"].difference == 1.0
    assert report.against_all["orchestrator_only"].difference == -1.0
    with pytest.raises(ValueError):
        compare_placement(team, lib, tasks, {"all": {"coder"}})
