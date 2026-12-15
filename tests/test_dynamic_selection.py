"""Regression coverage for local, evidence-dependent selection."""

import pytest

from agentexp import Conditions, ExperienceLibrary, ExperienceUnit, IntentProfile, Lesson
from agentexp.model import Condition, Relation
from agentexp.utilization.context import Context, Query
from agentexp.utilization.retrieval import Candidate
from agentexp.utilization.selection import Selector


def candidate(uid, subject="chart", strength=0.7, *, when="chart export", point=None, source=None):
    unit = ExperienceUnit(
        id=uid,
        status="admitted",
        source=source,
        intent=IntentProfile(
            subject=subject, operation="choose", decision_variable="format", version=2
        ),
        conditions=Conditions(when=when),
        guidance=Lesson(text=f"Use option {uid}"),
    )
    return Candidate(
        unit,
        score=1.0,
        relevance=strength,
        semantic=strength,
        task_similarity=strength,
        demand=point,
    )


@pytest.fixture
def selector(store):
    return Selector(
        store, complementary=True, dynamic_selection=True, explore_every=0, max_units=6
    )


def test_weak_pool_abstains_even_if_first_rank_is_high(selector):
    q = Query(task="repair canal lining")
    pool = [candidate("a", "watermark", 0.59, when="language watermarking")]
    s = selector.select(pool, Context(), q)
    assert s.decision == "none" and s.searches == 1
    assert s.excluded[0][1].startswith("insufficient support")
    old = Selector(selector.store, complementary=True, explore_every=0)
    assert old.select(pool, Context(), q).items


def test_repeated_evidence_stops_and_fresh_decision_can_enter(selector):
    q = Query(task="chart export and image compression", points=["chart", "image compression"])
    a = candidate("a", point=0, source="doc:first")
    b = candidate("b", point=0, source="doc:first")
    c = candidate("c", "image", when="image compression", point=1, source="doc:other")
    s = selector.select([a, b, c], Context(), q)
    assert {i.unit.id for i in s.items} == {"a", "c"}
    assert {i.point for i in s.items} == {0, 1}
    assert ("b", "insufficient additional support") in s.excluded


def test_paraphrase_alone_cannot_force_weak_match(selector):
    q = Query(task="restore canal", points=["chart export"])
    c = candidate("a", strength=0.76, point=0)
    c.task_similarity = 0.37
    assert not selector.select([c], Context(), q).items
    c.task_similarity = 0.76
    assert selector.select([c], Context(), q).items


@pytest.mark.parametrize("task", ["chart export without internet", "chart export，禁止联网"])
def test_explicit_conflict_also_blocks_required_units(selector, task):
    q = Query(task=task)
    a = candidate("a", strength=0.95)
    b = candidate("b", strength=0.94, when="chart export requires internet access")
    for c in [a, b]:
        selector.store.put_unit(c.unit)
    selector.store.add_relation(Relation(type="requires", src="a", dst="b"))
    for pool in [[a], [a, b]]:
        s = selector.select(pool, Context(), q)
        assert not s.items
        assert any("online prerequisite" in why for _, why in s.excluded)


def test_runtime_facts_and_free_text_exclusions(selector):
    c = candidate("a", strength=0.95)
    c.unit.conditions.items = [
        Condition(kind="task", statement="private project", excludes=True),
        Condition(kind="tool", statement="printer", key="tool:printer"),
    ]
    q = Query(task="chart export, private project")
    assert not selector.select([c], Context(), q).items
    other = Query(task="chart export, public project")
    assert not selector.select([c], Context(tools=[]), other).items
    assert selector.select([c], Context(), other).items[0].open_checks


def test_config_is_scoped_and_overridable():
    with ExperienceLibrary.open(":memory:") as default:
        assert not default.selector_options.get("dynamic_selection")
    with ExperienceLibrary.open(":memory:", intent_first=True) as experimental:
        assert experimental.selector_options["dynamic_selection"]
    with ExperienceLibrary.open(
        ":memory:", intent_first=True, selector_options={"dynamic_selection": False}
    ) as old:
        assert not old.selector_options["dynamic_selection"]
