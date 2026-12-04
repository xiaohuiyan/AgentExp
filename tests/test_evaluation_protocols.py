"""Sections 7.3-7.5 protocols, on a deterministic agent: it solves an import failure when the
library supplies guidance for it, and solves ``[easy]`` tasks without help."""

import pytest
from helpers import FakeEmbedder, env_check_lesson

from agentexp import ExperienceLibrary, Step, Trajectory
from agentexp.evaluation import (
    EvalTask,
    LearningConfig,
    checkpoint_audit,
    compare_access,
    mechanism_contrast,
    replay,
    stream_comparison,
    utilization_report,
)
from agentexp.mechanism import Provenance
from agentexp.model import Conditions, ExperienceUnit, Lesson
from agentexp.organization import index_unit

ERROR = "ModuleNotFoundError: No module named 'requests'"


def agent(task, library):
    first = Step(action="run: pytest", observation=ERROR, error=ERROR)
    guided = False
    if library is not None:
        g = library.utilize(task.task, [first], task.context, task_family=task.family)
        guided = not g.is_empty()
    ok = guided or "[easy]" in task.task
    steps = [first]
    if ok:
        steps += [
            Step(action="read: requirements.txt", observation="requests==2.32.3"),
            Step(action="run: pip install -r requirements.txt", observation="installed"),
            Step(action="run: pytest", observation="12 passed"),
        ]
    return Trajectory(task=task.task, steps=steps, outcome="success" if ok else "failure")


def task(name, easy=False):
    return EvalTask(
        f"Make the failing tests of {name} pass{' [easy]' if easy else ''}",
        family="python-test-repair",
        id=name,
    )


@pytest.fixture
def built(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", embedder=FakeEmbedder())
    lib.form(repair_trajectory)
    lib.maintain()
    assert lib.units(status="admitted")
    return lib


def test_fork_is_independent(built):
    copy = built.fork()
    unit = copy.units(status="admitted")[0]
    copy.retire(unit.id, "only in the copy")
    assert built.get(unit.id).status == "admitted"


def test_access_comparison_splits_tasks_and_counts_the_controls_budget(built):
    tasks = [task("shop"), task("billing"), task("docs", easy=True)]
    report = compare_access(agent, built, tasks, repeats=2, baseline_attempts=2)
    assert report.transitions.only_with == ["shop", "billing"]
    assert report.transitions.both == ["docs"] and report.transitions.only_without == []
    assert report.success.difference == pytest.approx(2 / 3) and report.success.n == 6
    without = [r for r in report.runs if r.condition == "without"]
    assert {r.attempts for r in without if r.task_id == "shop"} == {2}
    assert report.cost_with.embed_calls > 0  # consultations were metered
    assert report.preparation.seconds > 0
    assert report.preparation_per_use(4).seconds == pytest.approx(report.preparation.seconds / 4)
    assert built.store.list_usage() == []  # the comparison ran on a fork


def test_an_agent_that_changes_the_library_is_refused(built):
    def meddling(task, library):
        if library is not None:
            for unit in library.units(status="admitted"):
                library.retire(unit.id, "meddling")
        return Trajectory(task=task.task, outcome="success")

    with pytest.raises(RuntimeError, match="changed the library"):
        compare_access(meddling, built, [task("shop")])


def test_stream_comparison_scores_before_learning(repair_trajectory):
    empty = ExperienceLibrary.open(":memory:", sweep_every=1)
    stream = [task("a", easy=True), task("b"), task("c"), task("d")]
    report = stream_comparison(agent, empty, stream, window=2, no_experience=True)
    upd = {r.task_id: r.success for r in report.runs if r.condition == "updating"}
    frz = {r.task_id: r.success for r in report.runs if r.condition == "frozen"}
    # The first hard task follows one learned from: the updating copy solves it, the frozen not.
    assert upd == {"a": True, "b": True, "c": True, "d": True}
    assert frz == {"a": True, "b": False, "c": False, "d": False}
    assert [w.difference.difference for w in report.windows] == [0.5, 1.0]
    assert report.windows[0].by_family["python-test-repair"].n == 2
    assert report.windows[-1].state.units.get("admitted", 0) > 0
    assert report.regressions == [] and report.update_cost.seconds > 0
    assert set(report.run_cost) == {"updating", "frozen", "none"}
    assert empty.units() == []


def test_checkpoint_audit_reports_acquisition_and_keeps_audits_out_of_learning():
    empty = ExperienceLibrary.open(":memory:", sweep_every=1)
    stream = [task("a", easy=True), task("b")]
    audit = [task("held-out-1"), task("held-out-2")]
    report = checkpoint_audit(agent, empty, stream, audit, checkpoints=[0, 1, 2])
    final = {c.config: c for c in report.checkpoints if c.after == 2}
    assert final["no_experience"].success == 0 and final["fixed_repository"].success == 0
    after_one = next(
        c for c in report.checkpoints if c.config == "repository_updates" and c.after == 1
    )
    assert after_one.acquired == ["held-out-1", "held-out-2"]
    assert final["repository_updates"].retained == ["held-out-1", "held-out-2"]
    assert final["repository_updates"].regressed == []
    assert final["repository_updates"].cost.seconds > final["fixed_repository"].cost.seconds
    assert len(report.stream_runs) == 2 * 3 and len(report.audit_runs) == 3 * 2 * 3
    assert all(r.task_id.startswith("held-out") for r in report.audit_runs)


def test_mechanism_contrast_records_provenance_and_needs_a_pre_acquisition_audit(built):
    revised = LearningConfig(
        "no_formation",
        configure=lambda lib: lib.fork(
            formers=[], provenance=Provenance(produced_by="optimizer", selection="ablation")
        ),
    )
    original = LearningConfig("original")
    # From a start that already solves the audit, the mechanisms differ in nothing.
    stream = [task("a", easy=True)]
    report = checkpoint_audit(
        agent, built, stream, [task("held-out")], checkpoints=[0, 1], configs=[original, revised]
    )
    contrast = mechanism_contrast(report, "original", "no_formation")
    assert contrast.immediate == 0 and contrast.difference_in_differences == 0
    described = report.configs["no_formation"]
    assert described["produced_by"] == contrast.produced_by == "optimizer"
    assert described["changes"] == contrast.changes == ["formers"]
    assert described["parent"] == report.configs["original"]["mechanism"] == built.mechanism.id
    assert contrast.mechanisms["no_formation"] == described["mechanism"] != built.mechanism.id
    with pytest.raises(ValueError):
        mechanism_contrast(
            checkpoint_audit(agent, built, stream, [task("x")], checkpoints=[1], configs=[original]),
            "original",
            "original",
        )


def test_mechanism_contrast_credits_the_mechanism_that_learns():
    empty = ExperienceLibrary.open(":memory:", sweep_every=1)
    configs = [
        LearningConfig("original"),
        LearningConfig("no_formation", configure=lambda lib: lib.fork(formers=[])),
    ]
    report = checkpoint_audit(
        agent, empty, [task("a", easy=True)], [task("held-out")], checkpoints=[0, 1],
        configs=configs,
    )
    contrast = mechanism_contrast(report, "original", "no_formation")
    assert contrast.gain_original == 1.0 and contrast.gain_revised == 0.0
    assert contrast.difference_in_differences == -1.0
    assert contrast.area["original"] == pytest.approx(0.5)


def test_protocols_close_every_copy_they_make(built, monkeypatch):
    import sqlite3

    made: list[ExperienceLibrary] = []
    fork = ExperienceLibrary.fork

    def tracked(self, *args, **kwargs):
        copy = fork(self, *args, **kwargs)
        made.append(copy)
        return copy

    monkeypatch.setattr(ExperienceLibrary, "fork", tracked)
    stream, audit = [task("a"), task("b")], [task("c")]
    compare_access(agent, built, [task("shop")])
    stream_comparison(agent, built, stream, window=1)
    checkpoint_audit(agent, built, stream, audit, checkpoints=[0, 2])
    assert len(made) > 4
    for copy in made:
        with pytest.raises(sqlite3.ProgrammingError):  # closed
            copy.store.get_meta("schema_version")
    assert built.store.get_meta("schema_version")  # the original stays open


def test_checkpoints_must_lie_within_the_stream(built):
    with pytest.raises(ValueError):
        checkpoint_audit(agent, built, [task("a")], [task("b")], checkpoints=[2])


def test_utilization_report_scores_selection_and_missed_consultations(built):
    with built.episode("Fix the tests", mode="frozen") as ep:
        ep.record(Step(action="run: pytest", observation=ERROR, error=ERROR))
        g = ep.consult()
        ep.mark_applied(g.unit_ids()[:1])
        ep.finish("success")
    nothing = built.utilize("Write the release notes", [])
    used = g.unit_ids()
    report = utilization_report(
        built.store,
        relevant={g.usage_id: {used[0]}, nothing.usage_id: set()},
        needed=[(ep.id, 1), (ep.id, 3)],
    )
    assert report.consultations == 2 and report.by_gate == {"manual": 2}
    assert report.selection.pool_recall == 1.0 and report.selection.delivery_recall == 1.0
    assert report.applied_share == pytest.approx(1 / len(used))
    assert report.missed == 0.5
    assert report.cost.embed_calls > 0
    scores = report.selection
    if nothing.is_empty():
        assert (scores.correct_abstentions, scores.false_supplies) == (1, 0)
    else:
        assert (scores.correct_abstentions, scores.false_supplies) == (0, 1)


def test_four_condition_replay_separates_benefit_from_presence(built):
    unit = env_check_lesson("traj_x").model_copy(update={"status": "admitted"})
    built.store.put_unit(unit)
    index_unit(built.store, built.embedder, unit)
    key = unit.guidance_text()

    def runner(task, guidance):
        ok = guidance is not None and key in guidance.render()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    replacement = ExperienceUnit(
        guidance=Lesson(text="Check the active interpreter before editing code."),
        conditions=Conditions(when="tests fail at import"),
        status="admitted",
    )
    report = replay(runner, built, "Fix the import failure", unit.id, replacement=replacement)
    assert report.rates == {"original": 1.0, "none": 0.0, "replacement": 0.0, "irrelevant": 0.0}
    assert report.net.difference == 1.0 and report.beyond_presence.difference == 1.0
    assert 0 < len(report.irrelevant_text) <= len(key)
