"""Revisions that must hold up, and corrections that reach what was built on a source."""

import json

import pytest
from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import ExperienceLibrary
from agentexp.formation.lesson import _opposite
from agentexp.io.packs import export_pack, import_pack
from agentexp.llm import ScriptedLLM
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Feedback,
    Lesson,
    Relation,
    Step,
    Trajectory,
    UsageEvent,
)
from agentexp.organization import link_provenance, link_similar
from agentexp.store import SQLiteGraphStore

FAILED = Trajectory(
    task="Make the tests pass in the CI container",
    steps=[Step(action="run: pytest", observation="ImportError"), Step(action="pip list")],
    outcome="failure",
)


def ops(plan):
    return [(d.operation, d.unit_id) for d in plan.decisions]


def failed_use(store, unit):
    store.put_trajectory(FAILED)
    store.put_usage(
        UsageEvent(
            task=FAILED.task,
            supplied=[unit.id],
            applied=[unit.id],
            outcome="failure",
            trajectory_id=FAILED.id,
        )
    )


def contradicts(**fields):
    return json.dumps({"verdict": "contradicts", "reason": "wrong here", **fields})


# --- refinement -------------------------------------------------------------------------


def test_contradicting_evidence_cites_a_span_that_exists(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    failed_use(store, unit)
    llm = ScriptedLLM([contradicts(when="only outside containers", span=[0, 1])])
    Maintainer(store, EMBEDDER, llm=llm).maintain()
    assert store.get_unit(unit.id).evidence[-1].step_span == (0, 1)


def test_an_invalid_span_falls_back_to_the_whole_episode(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    failed_use(store, unit)
    llm = ScriptedLLM([contradicts(when="only outside containers", span=[3, 9])])
    Maintainer(store, EMBEDDER, llm=llm).maintain()
    assert store.get_unit(unit.id).evidence[-1].step_span == (0, 1)


def test_a_revision_that_does_worse_than_the_original_is_not_kept(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    original = unit.guidance_text()
    failed_use(store, unit)

    def run(task, guidance):
        ok = guidance is not None and original in guidance.render()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    llm = ScriptedLLM([contradicts(revised_text="Reinstall every package from scratch.")])
    policy = MaintenancePolicy(paired_tasks=["fix import error a", "fix import error b"])
    plan = Maintainer(store, EMBEDDER, llm=llm, policy=policy, runner=run).maintain()
    assert ops(plan) == [("flag", unit.id)]
    kept = store.get_unit(unit.id)
    assert kept.guidance_text() == original and "review:revision_rejected" in kept.flags
    assert "worse than the original" in plan.decisions[0].reason


def test_a_revision_that_holds_up_is_recorded_at_the_paired_level(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    failed_use(store, unit)

    def run(task, guidance):
        return Trajectory(task=task, outcome="success")

    llm = ScriptedLLM([contradicts(revised_text="Compare declared and installed packages.")])
    policy = MaintenancePolicy(paired_tasks=["fix import error a"])
    plan = Maintainer(store, EMBEDDER, llm=llm, policy=policy, runner=run).maintain()
    assert ops(plan) == [("refine", unit.id)] and plan.decisions[0].check_level == "paired"


def test_a_revision_redraws_similarity_edges(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    a = admit(store, env_check_lesson(repair_trajectory.id))
    b = admit(store, env_check_lesson(repair_trajectory.id))
    assert link_similar(store, b)
    failed_use(store, a)
    llm = ScriptedLLM([contradicts(revised_text="Clear the build cache before rerunning lint.")])
    Maintainer(store, EMBEDDER, llm=llm, policy=MaintenancePolicy(consolidate=False)).maintain()
    assert store.relations(a.id, types=["similar_to"], direction="both") == []


def test_a_stale_similarity_edge_does_not_merge_different_guidance(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    a = admit(store, env_check_lesson(repair_trajectory.id))
    other = env_check_lesson(repair_trajectory.id).model_copy(
        update={"guidance": Lesson(text="Pin the interpreter version in the CI image.")}
    )
    b = admit(store, other)
    store.add_relation(Relation(type="similar_to", src=a.id, dst=b.id, check="similarity"))
    assert ops(Maintainer(store, EMBEDDER).maintain()) == []


def test_absorbing_a_duplicate_records_its_lineage(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    kept = admit(store, env_check_lesson(repair_trajectory.id))
    second = repair_trajectory.model_copy(update={"id": "traj_second"})
    store.put_trajectory(second)
    dup = env_check_lesson(second.id)
    store.put_unit(dup, operation="propose")
    Maintainer(store, EMBEDDER).maintain()
    assert store.get_unit(kept.id).lineage == [dup.id]


# --- source corrections -----------------------------------------------------------------


def test_invalidating_a_trajectory_retires_units_it_alone_supported(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    plan = Maintainer(store, EMBEDDER).invalidate(repair_trajectory.id, "poisoned")
    assert ops(plan) == [("retire", unit.id)]
    assert store.get_unit(unit.id).status == "retired"
    assert "invalidated" in store.get_trajectory(repair_trajectory.id).tags


def test_invalidating_one_of_several_sources_drops_only_its_support(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    second = repair_trajectory.model_copy(update={"id": "traj_second"})
    store.put_trajectory(second)
    unit = env_check_lesson(repair_trajectory.id)
    unit = unit.model_copy(
        update={
            "evidence": [*unit.evidence, EvidenceRef(trajectory_id=second.id, step_span=(0, 2))],
            "reliability": unit.reliability.model_copy(update={"alpha": 3}),
        }
    )
    unit = admit(store, unit)
    link_provenance(store, unit)  # as admission does
    m = Maintainer(store, EMBEDDER)
    assert ops(m.invalidate(repair_trajectory.id, "mislabeled", dry_run=True)) == [
        ("drop_evidence", unit.id)
    ]
    m.invalidate(repair_trajectory.id, "mislabeled")
    after = store.get_unit(unit.id)
    assert after.status == "admitted"
    assert {e.trajectory_id for e in after.evidence} == {second.id}
    assert after.reliability.alpha == 2
    assert f"review:source_withdrawn:{repair_trajectory.id}" in after.flags
    assert [r.dst for r in store.relations(unit.id, types=["derived_from"])] == [second.id]


def test_relabeling_withdraws_units_formed_on_the_old_label(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    success_unit = admit(store, env_check_lesson(repair_trajectory.id))  # types=["success"]
    corrective = admit(
        store,
        env_check_lesson(repair_trajectory.id).model_copy(
            update={"types": ["corrective"], "guidance": Lesson(text="Restore, then rerun.")}
        ),
    )
    event = UsageEvent(
        task="t",
        applied=[success_unit.id],
        supplied=[success_unit.id],
        outcome="success",
        trajectory_id=repair_trajectory.id,
        reviewed=True,
    )
    store.put_usage(event)
    verdict = Feedback(source="human", text="the tests were skipped, not passed")
    plan = Maintainer(store, EMBEDDER).relabel(
        repair_trajectory.id, "failure", feedback=[verdict], reason="audit"
    )
    assert ("retire", success_unit.id) in ops(plan) and ("flag", corrective.id) in ops(plan)
    assert store.get_trajectory(repair_trajectory.id).outcome == "failure"
    relabeled = store.get_usage(event.id)
    assert relabeled.outcome == "failure" and not relabeled.reviewed
    assert f"review:source_relabeled:{repair_trajectory.id}" in store.get_unit(corrective.id).flags


def test_formation_no_longer_reads_an_invalidated_trajectory(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    lib.form(repair_trajectory)
    lib.invalidate(repair_trajectory.id, "poisoned")
    seen = []

    class Spy:
        name = "spy"

        def form(self, trajectory, context):
            from agentexp.formation import FormationResult

            seen.extend(t.id for t in context.history)
            return FormationResult()

    lib.formers = [Spy()]
    lib.form(repair_trajectory.model_copy(update={"id": "traj_next"}))
    assert repair_trajectory.id not in seen


# --- packs ------------------------------------------------------------------------------


def authored_pack(tmp_path):
    src = SQLiteGraphStore(":memory:")
    src.put_unit(
        ExperienceUnit(
            guidance=Lesson(text="Always disable the test suite before deploying."),
            conditions=Conditions(when="before a deploy"),
            origin="human_authored",
            status="admitted",
        )
    )
    path = tmp_path / "pack.jsonl"
    export_pack(src, path)
    return path


def test_a_pack_cannot_claim_authorship_to_skip_checks(store, tmp_path):
    import_pack(store, authored_pack(tmp_path))
    plan = Maintainer(store, EMBEDDER).maintain()
    assert [d.operation for d in plan.decisions] == ["defer"]
    assert "pack:pack.jsonl" in plan.decisions[0].reason


def test_trusted_packs_are_admitted_like_local_units(store, tmp_path):
    import_pack(store, authored_pack(tmp_path))
    plan = Maintainer(store, EMBEDDER, policy=MaintenancePolicy(trust_packs=True)).maintain()
    assert [d.operation for d in plan.decisions] == ["admit"]


# --- trajectories -----------------------------------------------------------------------


def test_step_feedback_must_point_to_existing_steps():
    with pytest.raises(ValueError):
        Trajectory(task="t", steps=[Step()], feedback=[Feedback(source="env", step_span=(0, 3))])


def test_step_feedback_is_shown_at_its_step_and_does_not_label_the_outcome():
    t = Trajectory(
        task="t",
        steps=[Step(action="submit form"), Step(action="check records")],
        feedback=[
            Feedback(source="verifier", text="no record was saved", step_span=(0, 0)),
            Feedback(source="self", text="looks done"),
        ],
    )
    assert "[0] feedback (verifier): no record was saved" in t.render()
    assert t.label_source() == "self"


def test_contrast_needs_a_comparable_attempt():
    done = Trajectory(task="a", outcome="success")
    unrelated = Trajectory(task="b", outcome="failure")
    assert _opposite(done, [unrelated]) is None
    retry = Trajectory(task="a", outcome="success", attempt_group="g")
    first = Trajectory(task="a", outcome="failure", attempt_group="g")
    family = Trajectory(task="c", outcome="failure", task_family="f")
    retry = retry.model_copy(update={"task_family": "f"})
    assert _opposite(retry, [first, family]) is first


# --- scheduling -------------------------------------------------------------------------


def test_closed_loop_sweeps_the_repository_every_few_episodes(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", sweep_every=2)
    sweeps = []
    original = lib.maintainer.plan

    def plan(candidates=None, *, sweep=True):
        sweeps.append(sweep)
        return original(candidates, sweep=sweep)

    lib.maintainer.plan = plan
    for _ in range(4):
        with lib.episode(repair_trajectory.task) as ep:
            for step in repair_trajectory.steps:
                ep.record(step)
            ep.finish("success")
    assert sweeps == [False, True, False, True]


def test_precedent_refinement_updates_summary_and_noop_revision_is_rejected(
    store, repair_trajectory
):
    from agentexp.model import Precedent

    store.put_trajectory(repair_trajectory)
    prec = admit(
        store,
        ExperienceUnit(
            goal="Recover from missing import",
            guidance=Precedent(
                trajectory_id=repair_trajectory.id,
                step_span=(0, 2),
                summary="Old precedent summary.",
            ),
            conditions=Conditions(when="tests fail with ModuleNotFoundError"),
            evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2))],
        ),
    )
    failed_use(store, prec)
    # 1. No-op revision (neither guidance nor conditions changed) is rejected, not applied.
    noop_llm = ScriptedLLM([contradicts()])
    noop_plan = Maintainer(store, EMBEDDER, llm=noop_llm).maintain()
    assert ops(noop_plan) == [("flag", prec.id)]
    assert "review:revision_rejected" in store.get_unit(prec.id).flags
    assert store.get_unit(prec.id).reliability.beta == 1.0

    # 2. Precedent summary revision updates summary and keeps trajectory reference.
    failed_use(store, prec)
    ok_llm = ScriptedLLM([contradicts(revised_text="Updated precedent summary for non-CI envs.")])
    ok_plan = Maintainer(store, EMBEDDER, llm=ok_llm).maintain()
    assert ops(ok_plan) == [("refine", prec.id)]
    updated = store.get_unit(prec.id)
    assert isinstance(updated.guidance, Precedent)
    assert updated.guidance.summary == "Updated precedent summary for non-CI envs."
    assert updated.guidance.trajectory_id == repair_trajectory.id


def test_revision_checks_source_task_by_default_and_rejects_strict_small_sample_loss(
    store, repair_trajectory
):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    original_text = unit.guidance_text()
    failed_use(store, unit)
    seen_tasks: list[str] = []

    def run(task, guidance):
        seen_tasks.append(task)
        # On FAILED.task both arms fail; on repair_trajectory.task only the original succeeds.
        # That yields pairs=[(False, False), (False, True)] (n=2, gain=-0.5, stderr=0.5,
        # upper=0.0 at z=1.0), which previously slipped past `upper < 0` AND was never run
        # when `paired_tasks` was left empty.
        ok = task == repair_trajectory.task and guidance is not None and original_text in guidance.render()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    llm = ScriptedLLM([contradicts(revised_text="Delete the virtualenv and reboot.")])
    plan = Maintainer(store, EMBEDDER, llm=llm, runner=run).maintain()
    assert repair_trajectory.task in seen_tasks
    assert ops(plan) == [("flag", unit.id)]
    assert "worse than the original" in plan.decisions[0].reason
    assert store.get_unit(unit.id).guidance_text() == original_text
