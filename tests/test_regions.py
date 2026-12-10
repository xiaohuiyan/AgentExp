"""Region-level consolidation (survey section 6.2.2): nomination, checked joint replacement,
and rollback of a region as a whole."""

import json

import pytest
from helpers import EMBEDDER, admit, env_check_lesson

from agentexp import Trajectory
from agentexp.llm.base import ScriptedLLM
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import Condition, Conditions, Lesson, Relation, UsageEvent

FAMILY = "python-test-repair"
WHEN = "tests fail at import time with ModuleNotFoundError"
ORIGINALS = [
    ("Carefully install the missing requirements with pip, then rerun pytest.",
     "network access", "permission:network"),
    ("Carefully prefer uv sync over pip when a uv.lock lockfile exists.",
     "a uv.lock file exists", "fact:uv_lock"),
    ("Carefully ask before installing system packages with apt.",
     "can use sudo", "permission:sudo"),
]
SHARED = (
    "When tests fail with ModuleNotFoundError, restore declared requirements: uv sync if "
    "uv.lock exists, else pip install; ask before apt."
)
TASKS = [
    "tests fail with ModuleNotFoundError: install the missing requirements",
    "ModuleNotFoundError in tests; a uv.lock lockfile exists",
    "ModuleNotFoundError for a system library; apt packages may be needed",
]
QUIET = dict(review_failures=False, consolidate=False, protect_coverage=False)


def region(store, trajectory):
    store.put_trajectory(trajectory)
    units = []
    for text, statement, key in ORIGINALS:
        unit = env_check_lesson(trajectory.id).model_copy(
            update={
                "guidance": Lesson(text=text),
                "conditions": Conditions(
                    when=WHEN, items=[Condition(kind="permission", statement=statement, key=key)]
                ),
                "task_family": FAMILY,
            }
        )
        units.append(admit(store, unit))
    for a, b in zip(units, units[1:], strict=False):
        store.add_relation(Relation(type="variant_of", src=a.id, dst=b.id, check="declared"))
    for unit, task in zip(units, TASKS, strict=True):
        store.put_usage(
            UsageEvent(task=task, task_family=FAMILY, supplied=[unit.id], applied=[unit.id],
                       outcome="success")
        )
    return units


def reply(units, *, conditions=None, fates=None, sources=None, text=SHARED):
    conditions = conditions or [
        {"kind": "permission", "statement": s, "key": k, "essential": True}
        for _, s, k in ORIGINALS
    ]
    fates = fates or [
        {"source": u.id, "statement": s, "fate": "preserved", "into": 0}
        for u, (_, s, _) in zip(units, ORIGINALS, strict=True)
    ]
    return json.dumps({
        "units": [{"text": text, "when": WHEN, "conditions": conditions}],
        "conditions": fates,
        "sources": sources or {u.id: [0] for u in units},
    })


def test_related_units_are_nominated_without_changing_guidance(store, repair_trajectory):
    units = region(store, repair_trajectory)
    plan = Maintainer(store, EMBEDDER, policy=MaintenancePolicy(**QUIET)).maintain()
    flags = {d.patch["flag"] for d in plan.decisions}
    assert {d.stage for d in plan.decisions} == {"consolidation"}
    assert len(flags) == 1 and next(iter(flags)).startswith("review:region:region_")
    assert sorted(d.unit_id for d in plan.decisions) == sorted(u.id for u in units)
    assert all(store.get_unit(u.id).guidance == u.guidance for u in units)
    again = Maintainer(store, EMBEDDER, policy=MaintenancePolicy(**QUIET)).maintain()
    assert again.decisions == []
    # Three related units fall short of a larger minimum, and nothing was refined.
    fewer = MaintenancePolicy(**QUIET, region_min_units=4)
    for u in units:
        unit = store.get_unit(u.id)
        store.put_unit(unit.model_copy(update={"flags": []}))
    assert Maintainer(store, EMBEDDER, policy=fewer).plan().decisions == []


def test_a_checked_replacement_is_applied_and_rolled_back_as_a_whole(store, repair_trajectory):
    units = region(store, repair_trajectory)
    m = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply(units)]))
    plan = m.consolidate_region([u.id for u in units])
    assert plan.notes == [] and [d.operation for d in plan.decisions] == ["consolidate_region"]
    assert "covers all 3 recorded requests" in plan.decisions[0].reason

    admitted = store.list_units(status="admitted")
    assert [u.guidance_text() for u in admitted] == [SHARED]
    new = admitted[0]
    assert set(new.lineage) == {u.id for u in units}
    assert new.evidence and all(e.derived for e in new.evidence)
    assert new.formed_by == "region_consolidation" and new.task_family == FAMILY
    for u in units:
        old = store.get_unit(u.id)
        assert old.status == "retired" and any(f.startswith("consolidated_into:") for f in old.flags)
        assert [r.dst for r in store.relations(u.id, types=["specializes"])] == [new.id]

    region_id = plan.decisions[0].patch["region"]["id"]
    m.rollback_region(region_id)
    assert store.get_unit(new.id).status == "retired"
    assert {store.get_unit(u.id).status for u in units} == {"admitted"}
    assert json.loads(store.get_meta(f"region:{region_id}"))["status"] == "rolled_back"


def test_a_region_with_a_purged_original_is_not_restored(store, repair_trajectory):
    units = region(store, repair_trajectory)
    m = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply(units)]))
    plan = m.consolidate_region([u.id for u in units])
    region_id = plan.decisions[0].patch["region"]["id"]
    [new] = store.list_units(status="admitted")
    m.retire(new.id, "superseded")
    m.purge(units[0].id, "contaminated")
    with pytest.raises(ValueError, match="purged"):
        m.rollback_region(region_id)
    assert {store.get_unit(u.id).status for u in units[1:]} == {"retired"}


def rejected(store, units, llm_reply, **kw):
    m = Maintainer(store, EMBEDDER, llm=ScriptedLLM([llm_reply]), **kw)
    plan = m.consolidate_region([u.id for u in units])
    assert plan.decisions == []
    assert {u.status for u in store.list_units()} == {"admitted"}
    return plan.notes[0]


def test_preservation_is_checked_not_taken_from_the_model(store, repair_trajectory):
    units = region(store, repair_trajectory)
    dropped = [{"kind": "permission", "statement": "network access", "key": "permission:network"}]
    note = rejected(store, units, reply(units, conditions=dropped))
    assert "said to be preserved but absent" in note


def test_every_condition_needs_a_fate_and_every_unit_a_destination(store, repair_trajectory):
    units = region(store, repair_trajectory)
    fates = [{"source": units[0].id, "statement": "network access", "fate": "preserved",
              "into": 0}]
    assert "no stated fate" in rejected(store, units, reply(units, fates=fates))
    omitted = [
        {"source": u.id, "statement": s, "fate": "omitted"}
        for u, (_, s, _) in zip(units, ORIGINALS, strict=True)
    ]
    assert "omitted without a reason" in rejected(store, units, reply(units, fates=omitted))
    lost = {units[0].id: [0], units[1].id: [0]}
    assert "goes to no new unit" in rejected(store, units, reply(units, sources=lost))
    assert "no usable replacement" in rejected(store, units, "not json")


def test_a_replacement_that_loses_a_request_fails_coverage(store, repair_trajectory):
    units = region(store, repair_trajectory)
    narrow = [
        {"kind": "permission", "statement": s, "key": k, "essential": True}
        for _, s, k in ORIGINALS
    ] + [{"kind": "executor", "statement": "a gpt model", "key": "executor:gpt"}]
    store.put_usage(
        UsageEvent(task=TASKS[0], executor="claude-opus-5-5", task_family=FAMILY,
                   supplied=[units[0].id], applied=[units[0].id], outcome="success")
    )
    assert "coverage" in rejected(store, units, reply(units, conditions=narrow))


def test_a_replacement_that_does_worse_than_the_region_is_not_kept(store, repair_trajectory):
    units = region(store, repair_trajectory)

    def runner(task, guidance):  # the agent needs the originals' "carefully"
        ok = guidance is not None and "Carefully" in guidance.render()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    policy = MaintenancePolicy(check_repeats=2)
    note = rejected(store, units, reply(units), runner=runner, policy=policy)
    assert "worse than the original region" in note


def test_a_sweep_replaces_regions_when_enabled(store, repair_trajectory):
    units = region(store, repair_trajectory)

    def runner(task, guidance):
        ok = guidance is not None and not guidance.is_empty()
        return Trajectory(task=task, outcome="success" if ok else "failure")

    policy = MaintenancePolicy(**QUIET, consolidate_regions=True)
    m = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply(units)]), runner=runner, policy=policy)
    plan = m.maintain()
    assert [d.operation for d in plan.decisions] == ["consolidate_region"]
    assert plan.decisions[0].check_level == "collection"
    assert [u.guidance_text() for u in store.list_units(status="admitted")] == [SHARED]


def test_region_and_absorb_preserve_document_provenance_and_protect_authored(
    store, repair_trajectory
):
    from agentexp.formation.document import NOT_OBSERVED
    from agentexp.maintenance.maintainer import _absorb
    from agentexp.model import EvidenceRef, ExperienceUnit, Reliability, Step
    from agentexp.utilization.selection import evidence_basis

    # 1. Explicit consolidate_region honors protect_authored.
    authored_units = region(store, repair_trajectory)
    store.put_unit(authored_units[0].model_copy(update={"origin": "human_authored"}))
    m_protected = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply(authored_units)]))
    blocked = m_protected.consolidate_region([u.id for u in authored_units])
    assert blocked.decisions == []
    assert any("human-authored" in n for n in blocked.notes)

    # 2. Region consolidation & _absorb over unobserved document units keep provenance and alpha=1.
    read_1 = Trajectory(
        task="Read Paper 1",
        steps=[Step(action="read", observation="finding 1")],
        outcome="unknown",
        tags=["reading", "doc"],
    )
    read_2 = Trajectory(
        task="Read Paper 2",
        steps=[Step(action="read", observation="finding 2")],
        outcome="unknown",
        tags=["reading", "doc"],
    )
    store.put_trajectory(read_1)
    store.put_trajectory(read_2)

    doc_a = admit(
        store,
        ExperienceUnit(
            goal="Repair missing imports",
            guidance=Lesson(
                text="Carefully inspect pyproject.toml before running pip install in tests.",
                analysis="Paper 1 finding.",
            ),
            conditions=Conditions(when=WHEN),
            evidence=[EvidenceRef(trajectory_id=read_1.id, step_span=(0, 0), derived=True)],
            reliability=Reliability(alpha=1.0, beta=1.0, notes=NOT_OBSERVED),
            origin="imported",
            source="doc:Paper 1",
            domain="SE / Testing",
            source_time="2026-02",
            tags=["document"],
            task_family="doc-family",
        ),
    )
    doc_b = admit(
        store,
        ExperienceUnit(
            goal="Repair missing imports",
            guidance=Lesson(
                text="Carefully check uv.lock before running uv sync for missing test modules.",
                analysis="Paper 2 finding.",
            ),
            conditions=Conditions(when=WHEN),
            evidence=[EvidenceRef(trajectory_id=read_2.id, step_span=(0, 0), derived=True)],
            reliability=Reliability(alpha=1.0, beta=1.0, notes=NOT_OBSERVED),
            origin="imported",
            source="doc:Paper 2",
            domain="SE / Testing",
            source_time="2026-02",
            tags=["document"],
            task_family="doc-family",
        ),
    )

    absorbed = _absorb(doc_a, doc_b)
    assert absorbed.reliability.alpha == 1.0
    assert absorbed.source == "doc:multiple documents"
    assert "not yet observed" in absorbed.reliability.notes
    # Absorbing real execution support clears the unobserved note and increments alpha.
    observed = _absorb(doc_a, env_check_lesson(repair_trajectory.id))
    assert observed.reliability.alpha == 2.0
    assert "not yet observed" not in observed.reliability.notes

    store.add_relation(Relation(type="variant_of", src=doc_a.id, dst=doc_b.id, check="declared"))
    store.put_usage(
        UsageEvent(
            task="tests fail at import time with ModuleNotFoundError",
            task_family="doc-family",
            supplied=[doc_a.id, doc_b.id],
            applied=[doc_a.id],
            outcome="success",
        )
    )
    doc_reply = json.dumps(
        {
            "units": [
                {
                    "text": "Check pyproject.toml or uv.lock before installing test dependencies.",
                    "analysis": "Combined paper findings.",
                    "when": WHEN,
                    "conditions": [],
                }
            ],
            "conditions": [],
            "sources": {doc_a.id: [0], doc_b.id: [0]},
        }
    )
    plan = Maintainer(store, EMBEDDER, llm=ScriptedLLM([doc_reply])).consolidate_region(
        [doc_a.id, doc_b.id]
    )
    assert [d.operation for d in plan.decisions] == ["consolidate_region"]
    consolidated = next(
        u
        for u in store.list_units(status="admitted")
        if u.task_family == "doc-family" and u.formed_by == "region_consolidation"
    )
    assert consolidated.origin == "imported"
    assert consolidated.source == "doc:multiple documents"
    assert consolidated.reliability.alpha == 1.0
    assert "not yet observed" in consolidated.reliability.notes
    assert consolidated.domain == "SE / Testing"
    assert consolidated.source_time == "2026-02"
    assert "document" in consolidated.tags
    basis = evidence_basis(consolidated) or ""
    assert "papers/documents" in basis and "not yet observed in execution" in basis
