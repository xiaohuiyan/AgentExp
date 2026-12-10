"""The model's review of experience: scores and feedback per unit, stored as evaluation
records apart from the units, never changing them."""

import json
import sqlite3

import pytest
from helpers import env_check_lesson, install_procedure

from agentexp import ExperienceLibrary
from agentexp.evaluation import CRITERIA, Reviewer, current_reviews
from agentexp.evaluation.review import COMPONENTS, SURVEY_QUESTIONS, summarize
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Conditions, CriterionScore, ExperienceUnit, Lesson, Review
from agentexp.store import SQLiteGraphStore
from agentexp.store.sqlite import SCHEMA_VERSION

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


def test_criteria_follow_the_survey_questions_plus_two():
    assert list(CRITERIA) == [
        "evidential_support",
        "actionability",
        "applicability",
        "reasoning",
        "generality",
    ]
    assert set(SURVEY_QUESTIONS) == {"evidential_support", "actionability", "applicability"}
    assert set(COMPONENTS) == set(CRITERIA)


def test_reviews_are_records_and_change_no_unit(lib):
    before = {u.id: u for u in lib.units()}
    report = lib.assess(review="missing", diagnostics=False)
    run = report.review_run
    assert len(run.reviewed) == 2 and run.skipped == 0 and not run.errors
    assert {r.unit_id for r in run.reviewed} == {
        u.id for u in lib.units(status=["admitted", "candidate"])
    }  # retired left out
    for review in run.reviewed:
        assert review.score == 4.0 and review.feedback == REVIEW["feedback"]
        assert review.rubric == 3 and review.mechanism_id
        assert lib.review_of(review.unit_id) == review
    after = {u.id: u for u in lib.units()}
    assert after == before  # no version, reliability, or history change
    assert all(len(lib.store.history(i)) <= 1 for i in after)
    prompt = lib.llm.calls[0].prompt
    assert "Task: Make the failing test suite" in prompt and "outcome success" in prompt
    assert "action: run: pytest" in prompt and "error: " in prompt
    costs = lib.costs()
    assert costs["evaluation"].llm_calls == 2 and costs["maintenance"].llm_calls == 0
    assert report.review_summary()["reviewed"] == 2


def test_reviewed_units_are_skipped_unless_all_are_asked(lib):
    lib.assess(review="missing", diagnostics=False)
    calls = len(lib.llm.calls)
    again = lib.assess(review="missing", diagnostics=False).review_run
    assert not again.reviewed and again.skipped == 2 and len(lib.llm.calls) == calls
    redone = lib.assess(review="all", diagnostics=False).review_run
    assert len(redone.reviewed) == 2
    unit_id = redone.reviewed[0].unit_id
    assert len(lib.store.reviews(unit_id)) == 2  # kept, not overwritten


def test_a_review_survives_admission_but_not_a_rewrite(lib):
    candidate = lib.units(status="candidate")[0]
    lib.assess([candidate.id], review="missing", diagnostics=False)
    lib.store.put_unit(candidate.model_copy(update={"status": "admitted", "version": 2}))
    assert lib.review_of(candidate.id) is not None  # same guidance and conditions
    rewritten = candidate.model_copy(
        update={"conditions": Conditions(when="a different situation"), "version": 3}
    )
    lib.store.put_unit(rewritten)
    assert lib.review_of(candidate.id) is None  # it reviewed other text


def test_an_invalid_review_stores_nothing(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", llm=reviewer_llm("not json"))
    lib.add_trajectory(repair_trajectory)
    unit = env_check_lesson(repair_trajectory.id)
    lib.store.put_unit(unit)
    run = lib.assess(review="missing", diagnostics=False).review_run
    assert not run.reviewed and run.errors
    assert lib.review_of(unit.id) is None and lib.store.reviews() == []


def test_a_provider_error_skips_one_unit_not_the_whole_run(lib):
    calls = []

    def flaky(prompt):
        calls.append(prompt)
        if len(calls) == 1:
            raise ConnectionError("connection reset")
        return json.dumps(REVIEW)

    lib.llm = ScriptedLLM(flaky)
    report = lib.assess(review="all", diagnostics=False)
    run = report.review_run
    assert len(run.reviewed) == len(report.units) - 1
    assert run.errors == [f"review: ConnectionError: connection reset for {report.units[0].id}"]


def test_units_without_evidence_are_reviewed_as_citing_none():
    llm = reviewer_llm()
    unit = ExperienceUnit(
        guidance=Lesson(text="Prefer small commits."),
        conditions=Conditions(when="committing code"),
        origin="human_authored",
    )
    review = Reviewer(llm).review(unit, lambda _id: None)
    assert review is not None and review.content_hash == unit.content_hash()
    assert "(none cited)" in llm.calls[0].prompt and "human authored" in llm.calls[0].prompt


def test_reviewing_needs_a_model():
    with pytest.raises(ValueError):
        ExperienceLibrary.open(":memory:").assess(review="missing")


def test_purging_a_unit_removes_its_reviews(lib):
    unit = lib.units(status="candidate")[0]
    lib.assess([unit.id], review="missing", diagnostics=False)
    lib.store.put_unit(unit.model_copy(update={"status": "rejected"}))
    lib.purge(unit.id, "test")
    assert lib.store.reviews(unit.id) == []


def test_inline_reviews_of_a_version_2_library_move_to_records(tmp_path):
    path = tmp_path / "old.db"
    store = SQLiteGraphStore(path)
    unit = ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies first."),
        conditions=Conditions(when="import failure"),
    )
    store.put_unit(unit)
    store.close()
    # Simulate a version-2 file: the review sat inside the unit, under rubric-1 names.
    conn = sqlite3.connect(path)
    row = conn.execute("SELECT data FROM units WHERE id = ?", (unit.id,)).fetchone()
    data = json.loads(row[0])
    data["review"] = {
        "score": 3.5,
        "criteria": [
            {"criterion": "faithfulness", "score": 3, "comment": ""},
            {"criterion": "generality", "score": 4, "comment": ""},
        ],
        "feedback": "Name the failing import.",
        "reviewer": "scripted",
        "reviewed_at": "2026-11-01T00:00:00+00:00",
    }
    conn.execute("UPDATE units SET data = ? WHERE id = ?", (json.dumps(data), unit.id))
    conn.execute("UPDATE meta SET value = '2' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    store = SQLiteGraphStore(path)
    assert store.get_meta("schema_version") == SCHEMA_VERSION
    [review] = store.reviews(unit.id)
    assert review.rubric == 1 and review.score == 3.5
    assert [c.criterion for c in review.criteria] == ["evidential_support", "generality"]
    assert review.feedback == "Name the failing import."
    assert current_reviews(store, [store.get_unit(unit.id)]) == {unit.id: review}
    raw = sqlite3.connect(path).execute("SELECT data FROM units").fetchone()[0]
    assert "review" not in json.loads(raw)
    store.close()


def test_reviews_are_asked_for_in_the_library_language():
    for language, asked in [("zh", "in Simplified Chinese"), ("en", "in English")]:
        llm = ScriptedLLM(["{}", "{}"])
        unit = ExperienceUnit(guidance=Lesson(text="Check first."), conditions=Conditions(when="x"))
        Reviewer(llm, language=language).review(unit, lambda _: None)
        assert asked in (llm.calls[0].system or "")


def test_summarize_score_distribution_and_stats():
    units = [
        ExperienceUnit(guidance=Lesson(text=f"Lesson {i}"), conditions=Conditions(when="x"))
        for i in range(4)
    ]
    # Empty reviews
    empty = summarize(units, {})
    assert empty["reviewed"] == 0
    assert empty["stats"] == {"min": None, "median": None, "max": None}
    assert len(empty["distribution"]) == 8
    assert all(b["count"] == 0 for b in empty["distribution"])
    assert empty["criteria_distribution"] == {}

    # Boundary scores: 1.0 (bin 0), 3.0 (bin 4), 4.0 (bin 6), 5.0 (bin 7)
    scores_spec = [
        (1.0, [1, 1, 1, 1, 1]),
        (3.0, [3, 3, 3, 3, 3]),
        (4.0, [4, 4, 4, 4, 4]),
        (5.0, [5, 5, 5, 5, 5]),
    ]
    reviews = {}
    for u, (sc, crit_scores) in zip(units, scores_spec, strict=True):
        reviews[u.id] = Review(
            unit_id=u.id,
            unit_version=u.version,
            content_hash=u.content_hash(),
            score=sc,
            criteria=[
                CriterionScore(criterion=name, score=val)
                for name, val in zip(CRITERIA, crit_scores, strict=True)
            ],
            feedback="ok",
        )
    summary = summarize(units, reviews)
    assert summary["reviewed"] == 4
    assert summary["stats"] == {"min": 1.0, "median": 3.5, "max": 5.0}
    counts = [b["count"] for b in summary["distribution"]]
    assert counts == [1, 0, 0, 0, 1, 0, 1, 1]
    assert [b["level"] for b in summary["distribution"]] == [
        "bad",
        "bad",
        "bad",
        "bad",
        "warn",
        "warn",
        "good",
        "good",
    ]
    for name in CRITERIA:
        assert summary["criteria_distribution"][name] == [1, 0, 1, 1, 1]


def test_content_hash_matches_pre_rename_reasoning_key():
    import hashlib

    unit = ExperienceUnit(
        guidance=Lesson(text="Use caching.", analysis="Avoids recomputation.", decision_guide="Skip if stale."),
        conditions=Conditions(when="repeated reads"),
    )
    legacy_payload = json.dumps(
        {
            "guidance": {
                "analysis": "Avoids recomputation.",
                "kind": "lesson",
                "reasoning": "Skip if stale.",
                "text": "Use caching.",
            },
            "conditions": unit.conditions.model_dump(mode="json"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    expected = hashlib.sha256(legacy_payload.encode("utf-8")).hexdigest()[:16]
    assert unit.content_hash() == expected


def test_review_units_stops_early_and_keeps_completed_reviews(repair_trajectory):
    from agentexp.evaluation.review import review_units

    calls = 0

    def reply(_prompt: str) -> str:
        nonlocal calls
        calls += 1
        return json.dumps(REVIEW)

    lib = ExperienceLibrary.open(":memory:", llm=ScriptedLLM(reply))
    lib.add_trajectory(repair_trajectory)
    units = [
        env_check_lesson(repair_trajectory.id).model_copy(update={"status": "admitted"})
        for _ in range(4)
    ]
    for u in units:
        lib.store.put_unit(u)

    run = review_units(
        lib.store,
        lib.llm,
        units,
        should_stop=lambda: calls >= 2,
    )
    assert len(run.reviewed) == 1
    assert calls == 2
    assert len(current_reviews(lib.store, units)) == 1

