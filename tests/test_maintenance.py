import json

from helpers import EMBEDDER, admit, env_check_lesson

from agentexp.llm import ScriptedLLM
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Feedback,
    Lesson,
    Relation,
    Reliability,
    Trajectory,
    UsageEvent,
)
from agentexp.organization import link_similar


def candidate(store, trajectory, **kw) -> ExperienceUnit:
    unit = env_check_lesson(trajectory.id).model_copy(update=kw)
    store.put_unit(unit, operation="propose")
    return unit


def ops(plan):
    return [(d.operation, d.unit_id) for d in plan.decisions]


def test_admission_admits_grounded_candidates_and_indexes_them(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory)
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("admit", unit.id)]
    assert plan.decisions[0].check_level == "support"
    stored = store.get_unit(unit.id)
    assert stored.status == "admitted" and stored.version == 2
    assert store.keys(unit.id)
    assert store.relations(unit.id, types=["derived_from"])
    assert [h.operation for h in store.history(unit.id)] == ["propose", "admit"]


def test_admission_rejects_candidates_whose_evidence_is_missing(store):
    unit = ExperienceUnit(
        guidance=Lesson(text="x"),
        conditions=Conditions(when="y"),
        evidence=[EvidenceRef(trajectory_id="traj_gone", step_span=(0, 1))],
    )
    store.put_unit(unit)
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("reject", unit.id)]
    assert "unknown trajectory" in plan.decisions[0].reason
    assert store.get_unit(unit.id).status == "rejected"


def second_episode(store, trajectory) -> Trajectory:
    other = trajectory.model_copy(update={"id": "traj_second"})
    store.put_trajectory(other)
    return other


def test_duplicate_candidate_is_absorbed_into_the_retained_unit(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    kept = admit(store, env_check_lesson(repair_trajectory.id))
    dup = candidate(store, second_episode(store, repair_trajectory))
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("absorb", dup.id)]
    assert plan.decisions[0].target_id == kept.id
    assert store.get_unit(dup.id).status == "rejected"
    merged = store.get_unit(kept.id)
    assert merged.reliability.alpha == 2 and len(merged.evidence) == 2
    assert store.relations(dup.id, types=["merged_into"])[0].dst == kept.id


def test_absorbing_the_same_evidence_twice_adds_no_support(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    kept = admit(store, env_check_lesson(repair_trajectory.id))
    candidate(store, repair_trajectory)
    Maintainer(store, EMBEDDER).maintain()
    merged = store.get_unit(kept.id)
    assert merged.reliability.alpha == 1 and len(merged.evidence) == 1


def test_near_duplicate_with_different_conditions_is_kept_apart(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    admit(store, env_check_lesson(repair_trajectory.id))
    other = candidate(
        store, repair_trajectory, conditions=Conditions(when="imports fail inside a container")
    )
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("admit", other.id)]


def test_self_labeled_candidates_can_be_deferred(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory, reliability=Reliability(label_source="self"))
    policy = MaintenancePolicy(defer_self_labeled=True)
    plan = Maintainer(store, EMBEDDER, policy=policy).maintain()
    assert ops(plan) == [("defer", unit.id)]
    assert store.get_unit(unit.id).status == "deferred"


def test_authored_skills_are_admitted_on_stated_conditions(store):
    skill = ExperienceUnit(
        guidance=Lesson(text="Run the linter before committing."),
        conditions=Conditions(when="before a commit"),
        origin="human_authored",
    )
    store.put_unit(skill)
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("admit", skill.id)]
    assert plan.decisions[0].check_level == "none"


def test_dry_run_changes_nothing(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory)
    plan = Maintainer(store, EMBEDDER).maintain(dry_run=True)
    assert ops(plan) == [("admit", unit.id)] and not plan.applied
    assert store.get_unit(unit.id).status == "candidate"


def failed_use(store, unit, trajectory) -> UsageEvent:
    store.put_trajectory(trajectory)
    event = UsageEvent(
        task=trajectory.task,
        supplied=[unit.id],
        applied=[unit.id],
        outcome="failure",
        trajectory_id=trajectory.id,
    )
    store.put_usage(event)
    return event


CONTAINER_FAILURE = Trajectory(
    task="Make the tests pass in the CI container",
    steps=[],
    outcome="failure",
    feedback=[Feedback(source="verifier", value=0.0, text="tests ran in a different venv")],
)


def test_failure_after_use_is_flagged_without_an_llm(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    event = failed_use(store, unit, CONTAINER_FAILURE)
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("flag", unit.id)]
    assert "review:failed_after_use" in store.get_unit(unit.id).flags
    assert store.get_usage(event.id).reviewed


def test_llm_refinement_narrows_conditions_and_records_the_counterexample(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    failed_use(store, unit, CONTAINER_FAILURE)
    reply = json.dumps(
        {
            "verdict": "contradicts",
            "reason": "the tests ran in another environment",
            "when": "tests fail at import time and run in the inspected environment",
            "add_conditions": [
                {
                    "kind": "environment",
                    "statement": "the tests run in the active environment",
                    "key": "fact:tests_use_active_env",
                }
            ],
        }
    )
    plan = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply])).maintain()
    assert ops(plan) == [("refine", unit.id)]
    refined = store.get_unit(unit.id)
    assert refined.version == 2
    assert refined.conditions.when.endswith("run in the inspected environment")
    assert refined.conditions.items[-1].key == "fact:tests_use_active_env"
    assert refined.evidence[-1].role == "contradicts"
    assert refined.reliability.beta == 2


def test_authored_units_are_flagged_not_rewritten(store):
    skill = ExperienceUnit(
        guidance=Lesson(text="Run the linter before committing."),
        conditions=Conditions(when="before a commit"),
        origin="human_authored",
        status="admitted",
    )
    store.put_unit(skill)
    failed_use(store, skill, CONTAINER_FAILURE)
    llm = ScriptedLLM(lambda p: '{"verdict": "contradicts", "reason": "r", "when": "never"}')
    plan = Maintainer(store, EMBEDDER, llm=llm).maintain()
    assert ops(plan) == [("flag", skill.id)]
    assert store.get_unit(skill.id).conditions.when == "before a commit"


def test_consolidation_merges_similar_units_with_the_same_conditions(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    a = admit(
        store,
        env_check_lesson(repair_trajectory.id).model_copy(
            update={"reliability": Reliability(alpha=3)}
        ),
    )
    b = admit(store, env_check_lesson(second_episode(store, repair_trajectory).id))
    link_similar(store, b)
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ops(plan) == [("merge", b.id)]
    assert plan.decisions[0].target_id == a.id
    assert store.get_unit(b.id).status == "retired"
    assert len(store.get_unit(a.id).evidence) == 2


def test_low_reliability_units_are_retired_and_dependents_flagged(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    weak = admit(
        store,
        env_check_lesson(repair_trajectory.id).model_copy(
            update={"reliability": Reliability(alpha=1, beta=6)}
        ),
    )
    step = admit(
        store, ExperienceUnit(guidance=Lesson(text="sub-step"), conditions=Conditions(when="w"))
    )
    store.add_relation(Relation(type="part_of", src=step.id, dst=weak.id))
    plan = Maintainer(store, EMBEDDER).maintain()
    assert ("retire", weak.id) in ops(plan)
    assert store.get_unit(weak.id).status == "retired"
    assert f"review:depends_on_retired:{weak.id}" in store.get_unit(step.id).flags


def test_rollback_restores_an_earlier_version(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory)
    m = Maintainer(store, EMBEDDER)
    m.maintain()
    m.retire(unit.id, "manual check")
    restored = m.rollback(unit.id, 2)
    assert restored.status == "admitted" and restored.version == 4
    assert store.history(unit.id)[-1].operation == "rollback"


def runner_where(helps: bool):
    def run(task, guidance):
        ok = helps and guidance is not None and not guidance.is_empty()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    return run


def test_paired_check_admits_only_units_that_help(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory)
    policy = MaintenancePolicy(paired_tasks=["fix import error a", "fix import error b"])
    plan = Maintainer(store, EMBEDDER, policy=policy, runner=runner_where(True)).maintain(
        dry_run=True
    )
    assert ops(plan) == [("admit", unit.id)] and plan.decisions[0].check_level == "paired"
    plan = Maintainer(store, EMBEDDER, policy=policy, runner=runner_where(False)).maintain(
        dry_run=True
    )
    assert ops(plan) == [("reject", unit.id)] and "paired" in plan.decisions[0].reason


def test_collection_check_compares_the_library_with_and_without_the_unit(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = candidate(store, repair_trajectory)
    seen = []

    def run(task, guidance):
        seen.append(guidance.unit_ids() if guidance else [])
        return Trajectory(task=task, outcome="success" if unit.id in seen[-1] else "failure")

    policy = MaintenancePolicy(
        collection_tasks=["tests fail at import time with ModuleNotFoundError"]
    )
    plan = Maintainer(store, EMBEDDER, policy=policy, runner=run).maintain(dry_run=True)
    assert ops(plan) == [("admit", unit.id)] and plan.decisions[0].check_level == "collection"
    assert [unit.id] in seen and [] in seen
