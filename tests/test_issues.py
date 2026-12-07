"""Issues: the units that need attention, gathered per unit from the review, the diagnostics,
usage, reliability, and maintenance flags. Reading them writes nothing."""

from helpers import env_check_lesson, install_procedure

from agentexp.evaluation import CRITERIA, Finding, find_issues, health
from agentexp.model import CriterionScore, Reliability, Review, UsageEvent


def _review(unit, score=4, weak=None):
    criteria = [
        CriterionScore(criterion=c, score=1 if c == weak else score, comment=f"{c} note")
        for c in CRITERIA
    ]
    return Review(
        unit_id=unit.id,
        unit_version=unit.version,
        content_hash=unit.content_hash(),
        score=sum(c.score for c in criteria) / len(criteria),
        criteria=criteria,
        feedback="fix it",
        reviewer="test",
    )


def test_issues_gather_every_source_and_order_by_severity():
    good = env_check_lesson("t1")
    weak = install_procedure("t1")
    low = env_check_lesson("t1").model_copy(update={"flags": ["review:sole_recovery", "other"]})
    failing = env_check_lesson("t1").model_copy(
        update={"reliability": Reliability(alpha=1, beta=5)}
    )
    unreviewed = install_procedure("t1")
    units = [good, weak, low, failing, unreviewed]
    reviews = {
        good.id: _review(good),
        weak.id: _review(weak, weak="applicability"),
        low.id: _review(low, score=2),
        failing.id: _review(failing),
    }
    usage = [
        UsageEvent(task="fix import", applied=[failing.id], outcome="failure"),
        UsageEvent(task="seen", applied=[good.id], outcome="failure", reviewed=True),
        UsageEvent(task="ok", applied=[good.id], outcome="success"),
    ]
    findings = [Finding(unreviewed.id, "long", "guidance has 2000 chars"), Finding("x", "long", "")]

    issues = find_issues(units, reviews, findings, usage)

    by_id = {x.unit.id: x for x in issues}
    assert good.id not in by_id  # a reviewed unit with no problem is healthy
    assert [i.kind for i in by_id[low.id].issues] == ["low_score", *["weak_criterion"] * 5, "flagged"]
    assert by_id[low.id].issues[-1].detail == "review:sole_recovery"  # other flags are not issues
    assert [(i.kind, i.criterion) for i in by_id[weak.id].issues] == [
        ("weak_criterion", "applicability")
    ]
    assert {i.kind for i in by_id[failing.id].issues} == {"failed_use", "low_reliability"}
    assert next(i for i in by_id[failing.id].issues if i.kind == "failed_use").count == 1
    assert [i.kind for i in by_id[unreviewed.id].issues] == ["long"]
    # high (lowest score first), then medium, then low
    assert [x.unit.id for x in issues] == [low.id, failing.id, weak.id, unreviewed.id]
    assert [x.severity for x in issues] == ["high", "high", "medium", "low"]

    summary = health(units, reviews, issues)
    assert summary["units"] == 5 and summary["reviewed"] == 4
    assert summary["with_issues"] == 4 and summary["healthy"] == 1 and summary["unchecked"] == 0
    assert summary["severity"] == {"high": 2, "medium": 1, "low": 1}
    assert summary["kinds"]["weak_criterion"] == 2 and summary["kinds"]["long"] == 1


def test_an_unreviewed_unit_without_findings_is_unchecked_not_healthy():
    unit = env_check_lesson("t1")
    assert find_issues([unit], {}) == []
    assert health([unit], {}, [])["unchecked"] == 1
    assert health([unit], {}, [])["healthy"] == 0
