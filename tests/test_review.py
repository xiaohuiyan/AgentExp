"""Reviewing experience already in the library: scores and feedback per unit, advisory."""

import json

import pytest
from helpers import env_check_lesson, install_procedure

from agentexp import ExperienceLibrary
from agentexp.formation.review import CRITERIA, CandidateReviewer
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Conditions, ExperienceUnit, Lesson

REVIEW = {
    "scores": [{"criterion": c, "score": 4, "comment": f"{c} ok"} for c in CRITERIA],
    "feedback": "Grounded in the run; say when not to install.",
}


def reviewer_llm(review=REVIEW):
    return ScriptedLLM(lambda prompt: review if isinstance(review, str) else json.dumps(review))


@pytest.fixture
def lib(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", llm=reviewer_llm())
    lib.add_trajectory(repair_trajectory)
    lesson = env_check_lesson(repair_trajectory.id).model_copy(update={"status": "admitted"})
    procedure = install_procedure(repair_trajectory.id)
    retired = env_check_lesson(repair_trajectory.id).model_copy(update={"status": "retired"})
    for unit in (lesson, procedure, retired):
        lib.store.put_unit(unit)
    return lib


def test_existing_units_are_reviewed_and_stored_as_a_new_version(lib, repair_trajectory):
    run = lib.review()
    assert len(run.reviewed) == 2 and run.skipped == 0 and not run.errors
    assert {u.status for u in run.reviewed} == {"admitted", "candidate"}  # retired left out
    for unit in run.reviewed:
        stored = lib.get(unit.id)
        assert stored.review.score == 4.0 and stored.review.feedback == REVIEW["feedback"]
        assert stored.version == 2
        assert stored.reliability.alpha == 1.0  # advisory: reliability untouched
        history = lib.store.history(unit.id)
        assert history[-1].operation == "review" and "4.0/5" in history[-1].reason
    prompt = lib.llm.calls[0].prompt
    assert "Task: Make the failing test suite" in prompt and "outcome success" in prompt
    assert "action: run: pytest" in prompt and "error: " in prompt
    assert lib.costs()["maintenance"].llm_calls == 2


def test_reviewed_units_are_skipped_unless_redone(lib):
    lib.review()
    calls = len(lib.llm.calls)
    again = lib.review()
    assert not again.reviewed and again.skipped == 2 and len(lib.llm.calls) == calls
    redone = lib.review(redo=True, limit=1)
    assert len(redone.reviewed) == 1 and redone.reviewed[0].version == 3


def test_a_unit_can_be_reviewed_by_id_and_rolled_back(lib):
    unit = lib.units(status="admitted")[0]
    run = lib.review([unit.id])
    assert [u.id for u in run.reviewed] == [unit.id]
    lib.rollback(unit.id, 1)
    assert lib.get(unit.id).review is None


def test_an_invalid_review_stores_nothing(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", llm=reviewer_llm("not json"))
    lib.add_trajectory(repair_trajectory)
    unit = env_check_lesson(repair_trajectory.id)
    lib.store.put_unit(unit)
    run = lib.review()
    assert not run.reviewed and run.errors
    assert lib.get(unit.id).review is None and lib.get(unit.id).version == 1


def test_units_without_evidence_are_reviewed_as_citing_none():
    llm = reviewer_llm()
    unit = ExperienceUnit(
        guidance=Lesson(text="Prefer small commits."),
        conditions=Conditions(when="committing code"),
        origin="human_authored",
    )
    review = CandidateReviewer(llm).review(unit, lambda _id: None)
    assert review is not None
    assert "(none cited)" in llm.calls[0].prompt and "human authored" in llm.calls[0].prompt


def test_reviewing_needs_a_model():
    with pytest.raises(ValueError):
        ExperienceLibrary.open(":memory:").review()
