"""Retirement tiers (survey section 6.4): downweighting by observed gain, archiving with a
coverage check and revalidated restore, and deletion that leaves a tombstone."""

import json

import pytest
from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import ExperienceLibrary
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import Relation, UsageEvent
from agentexp.utilization import Context
from agentexp.utilization.retrieval import Candidate
from agentexp.utilization.selection import Selector, gain_weight

ONLY_RETIREMENT = MaintenancePolicy(review_failures=False, consolidate=False)


def uses(store, unit_id, with_ok, without_ok, n=12, text=None):
    for applied, ok in ((True, with_ok), (False, without_ok)):
        for i in range(n):
            store.put_usage(
                UsageEvent(
                    task="t",
                    task_family="f",
                    supplied=[unit_id] if applied else [],
                    applied=[unit_id] if applied else [],
                    supplied_text={unit_id: text} if applied and text else {},
                    outcome="success" if i < ok else "failure",
                )
            )


def two_units(store, trajectory):
    store.put_trajectory(trajectory)
    a = admit(store, env_check_lesson(trajectory.id))
    b = admit(store, env_check_lesson(trajectory.id))
    return a, b


def test_a_sweep_caches_gain_and_selection_ranks_by_it(store, repair_trajectory):
    a, b = two_units(store, repair_trajectory)
    uses(store, a.id, with_ok=2, without_ok=11)
    Maintainer(store, EMBEDDER, policy=ONLY_RETIREMENT).maintain(dry_run=True)
    assert store.get_meta(f"gain:{a.id}") is None  # a dry run writes nothing
    Maintainer(store, EMBEDDER, policy=ONLY_RETIREMENT).maintain()
    cached = json.loads(store.get_meta(f"gain:{a.id}"))
    assert cached["sufficient"] and cached["gain"] < 0
    assert gain_weight(store, a.id) < 0.5 == gain_weight(store, b.id)  # b: no data, neutral

    pool = [Candidate(unit=a, score=1.0), Candidate(unit=b, score=1.0)]
    selector = Selector(store, explore_every=2, max_units=1)
    first, second = selector.select(pool, Context()), selector.select(pool, Context())
    assert not first.explored and [s.unit.id for s in first.items] == [b.id]
    assert second.explored  # an exploration turn ranks without gain


def test_consultations_record_exploration_turns(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:", selector_options={"explore_every": 1})
    lib.form(repair_trajectory)
    lib.maintain()
    g = lib.utilize("tests fail with ModuleNotFoundError", [], Context())
    assert lib.store.get_usage(g.usage_id).explored


def test_the_only_recovery_for_a_symptom_is_kept_for_review(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    a = admit(store, env_check_lesson(repair_trajectory.id))
    uses(store, a.id, with_ok=4, without_ok=11)
    plan = Maintainer(store, EMBEDDER, policy=ONLY_RETIREMENT).maintain()
    assert [(d.operation, d.patch) for d in plan.decisions] == [
        ("flag", {"flag": "review:sole_recovery"})
    ]
    assert plan.decisions[0].stage == "retirement"
    assert store.get_unit(a.id).status == "admitted"


def test_two_units_that_cover_each_other_cannot_both_retire(store, repair_trajectory):
    a, b = two_units(store, repair_trajectory)
    uses(store, a.id, with_ok=4, without_ok=11)
    uses(store, b.id, with_ok=4, without_ok=11)
    plan = Maintainer(store, EMBEDDER, policy=ONLY_RETIREMENT).maintain()
    assert sorted(d.operation for d in plan.decisions) == ["flag", "retire"]
    assert {store.get_unit(u.id).status for u in (a, b)} == {"admitted", "retired"}


def test_a_required_unit_is_kept_for_review(store, repair_trajectory):
    a, b = two_units(store, repair_trajectory)
    store.add_relation(Relation(type="requires", src=b.id, dst=a.id, check="declared"))
    uses(store, a.id, with_ok=4, without_ok=11)
    plan = Maintainer(store, EMBEDDER, policy=ONLY_RETIREMENT).maintain()
    assert [d.patch for d in plan.decisions if d.unit_id == a.id] == [
        {"flag": "review:required_by_admitted"}
    ]


def test_restore_revalidates_an_archived_unit(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    a = admit(store, env_check_lesson(repair_trajectory.id))
    m = Maintainer(store, EMBEDDER)
    with pytest.raises(ValueError):
        m.restore(a.id, "not archived")
    m.retire(a.id, "superseded")
    plan = m.restore(a.id, "the old environment is back")
    assert [d.operation for d in plan.decisions][:1] == ["admit"]
    restored = store.get_unit(a.id)
    assert restored.status == "admitted" and "restored" in restored.flags
    assert [h.operation for h in store.history(a.id)][-3:] == ["retire", "restore", "admit"]


def test_purge_erases_a_retired_unit_and_leaves_a_tombstone(store, repair_trajectory):
    a, b = two_units(store, repair_trajectory)
    uses(store, a.id, with_ok=1, without_ok=1, n=1, text="adapted text about a")
    store.add_relation(Relation(type="requires", src=b.id, dst=a.id, check="declared"))
    m = Maintainer(store, EMBEDDER)
    with pytest.raises(ValueError, match="retire"):
        m.purge(a.id, "privacy")
    m.retire(a.id, "leaked a secret")
    with pytest.raises(ValueError, match=b.id):
        m.purge(a.id, "privacy")
    m.retire(b.id, "depends on a")
    tombstone = m.purge(a.id, "privacy")

    assert store.get_unit(a.id) is None and store.keys(a.id) == []
    assert [(h.operation, h.snapshot) for h in store.history(a.id)] == [("purge", {})]
    assert tombstone.reason == "privacy"
    assert store.relations(b.id, direction="both") == []
    assert all(a.id not in e.supplied_text for e in store.list_usage())
    assert gain_weight(store, a.id) == 0.5
