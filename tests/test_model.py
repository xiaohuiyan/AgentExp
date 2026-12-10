import pytest
from pydantic import ValidationError

from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Feedback,
    Lesson,
    Precedent,
    Procedure,
    Reliability,
    Trajectory,
)


def lesson_unit(**kw) -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies before changing application logic."),
        conditions=Conditions(when="tests fail at import time"),
        **kw,
    )


def test_form_follows_guidance_kind():
    assert lesson_unit().form == "semantic"
    precedent = ExperienceUnit(
        guidance=Precedent(trajectory_id="traj_1", step_span=(0, 4), summary="fixed import"),
        conditions=Conditions(when="import failure"),
    )
    procedure = ExperienceUnit(
        guidance=Procedure(name="restore_dependency", steps=["inspect", "install", "rerun"]),
        conditions=Conditions(when="import failure"),
    )
    assert precedent.form == "trajectory"
    assert procedure.form == "procedural"


def test_new_unit_is_a_candidate_formed_by_an_agent():
    unit = lesson_unit()
    assert unit.status == "candidate"
    assert unit.origin == "agent_formed"
    assert unit.version == 1


def test_unit_round_trips_through_json_with_discriminated_guidance():
    unit = ExperienceUnit(
        guidance=Procedure(name="restore_dependency", steps=["inspect", "install"]),
        conditions=Conditions(
            when="import failure",
            items=[
                Condition(kind="permission", statement="may modify env", key="permission:write_env")
            ],
        ),
        evidence=[EvidenceRef(trajectory_id="traj_1", step_span=(0, 4))],
        types=["corrective"],
    )
    restored = ExperienceUnit.model_validate_json(unit.model_dump_json())
    assert restored == unit
    assert isinstance(restored.guidance, Procedure)


def test_unknown_types_are_rejected():
    with pytest.raises(ValidationError):
        lesson_unit(types=["advice"])


def test_reliability_is_a_beta_summary_of_support():
    r = Reliability()
    assert r.mean == pytest.approx(0.5)
    r2 = r.observe(supports=True).observe(supports=True).observe(supports=False)
    assert r2.alpha == 3 and r2.beta == 2
    assert r2.mean == pytest.approx(0.6)
    assert r2.variance < r.variance
    assert r.alpha == 1  # observe returns a new value


def test_span_exists_checks_bounds(repair_trajectory: Trajectory):
    assert repair_trajectory.span_exists((0, 4))
    assert repair_trajectory.span_exists((2, 2))
    assert not repair_trajectory.span_exists((3, 5))
    assert not repair_trajectory.span_exists((3, 1))


def test_label_source_prefers_the_most_independent_feedback(repair_trajectory: Trajectory):
    assert repair_trajectory.label_source() == "verifier"
    self_judged = repair_trajectory.model_copy(
        update={"feedback": [Feedback(source="self", text="looks done")]}
    )
    assert self_judged.label_source() == "self"
    assert repair_trajectory.model_copy(update={"feedback": []}).label_source() is None


def test_errors_lists_step_indices_with_error_signals(repair_trajectory: Trajectory):
    assert repair_trajectory.errors() == [(0, "ModuleNotFoundError: No module named 'requests'")]


def test_render_limits_to_a_span(repair_trajectory: Trajectory):
    text = repair_trajectory.render((3, 4))
    assert "pip install" in text and "12 passed" in text
    assert "pip show" not in text


def test_goal_normalizes_whitespace_rejects_legacy_task_and_hashes_when_set():
    with pytest.raises(ValidationError):
        ExperienceUnit.model_validate(
            {
                "guidance": {"kind": "lesson", "text": "Inspect declared dependencies."},
                "conditions": {"when": "import failure"},
                "task": "legacy field",
            }
        )
    empty_goal = ExperienceUnit.model_validate(
        {
            "guidance": {"kind": "lesson", "text": "Inspect declared dependencies."},
            "conditions": {"when": "import failure"},
            "goal": None,
        }
    )
    assert empty_goal.goal == ""
    plain = ExperienceUnit(
        guidance=Lesson(text="Inspect declared dependencies."),
        conditions=Conditions(when="import failure"),
    )
    assert empty_goal.content_hash() == plain.content_hash()

    named = ExperienceUnit(
        goal="  修复缺失测试依赖  ",
        guidance=Lesson(text="Inspect declared dependencies."),
        conditions=Conditions(when="import failure"),
    )
    assert named.goal == "修复缺失测试依赖"
    assert named.content_hash() != plain.content_hash()
    renamed_goal = named.model_copy(update={"goal": "提升测试运行速度"})
    assert renamed_goal.content_hash() != named.content_hash()
