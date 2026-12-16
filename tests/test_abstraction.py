"""Experience levels: formed experience is level 1, and abstraction distills related level n
units into a level n+1 unit that they specialize, without rewriting them."""

import json

from helpers import EMBEDDER, admit, env_check_lesson
from typer.testing import CliRunner

from agentexp import cli
from agentexp.cli import app
from agentexp.llm.base import ScriptedLLM
from agentexp.maintenance import Maintainer, MaintenancePolicy
from agentexp.model import Condition, Conditions, ExperienceUnit, Lesson, Relation
from agentexp.store import SQLiteGraphStore

WHEN = "tests fail at import time with ModuleNotFoundError"
MEMBERS = [
    ("Install the missing requirement with pip, then rerun pytest.", "network access",
     "permission:network"),
    ("Run uv sync when a uv.lock lockfile is present.", "a uv.lock file exists", "fact:uv_lock"),
    ("Ask the user before installing system packages through apt.", "can use sudo",
     "permission:sudo"),
]
ABSTRACT = "Restore the declared environment before editing code that fails to import."
ANALYSIS = "An import failure usually means the environment drifted from its declaration."
MEMBER_ANALYSIS = "The test environment lacks a package the project declares, so imports fail."
QUIET = dict(review_failures=False, consolidate=False, nominate_regions=False,
             protect_coverage=False)


def members(store, trajectory, level=1):
    store.put_trajectory(trajectory)
    units = []
    for text, statement, key in MEMBERS:
        unit = env_check_lesson(trajectory.id).model_copy(
            update={
                "guidance": Lesson(text=text, analysis=MEMBER_ANALYSIS),
                "conditions": Conditions(
                    when=WHEN, items=[Condition(kind="permission", statement=statement, key=key)]
                ),
                "task_family": "python-test-repair",
                "level": level,
            }
        )
        units.append(admit(store, unit))
    for a, b in zip(units, units[1:], strict=False):
        store.add_relation(Relation(type="variant_of", src=a.id, dst=b.id, check="declared"))
    return units


def reply(ids, *, text=ABSTRACT, instances=None, analysis=ANALYSIS):
    return json.dumps({
        "abstractions": [{
            "members": ids,
            "instances": instances if instances is not None else {i: "a case" for i in ids},
            "title": "Restore the environment first",
            "goal": "decide what to fix when tests fail to import",
            "text": text,
            "analysis": analysis,
            "when": WHEN,
        }]
    })


def maintainer(store, *replies, **policy):
    return Maintainer(
        store, EMBEDDER, llm=ScriptedLLM(list(replies)),
        policy=MaintenancePolicy(**{**QUIET, **policy}),
    )


def test_level_defaults_to_one_and_is_not_content(repair_trajectory):
    unit = env_check_lesson(repair_trajectory.id)
    assert unit.level == 1
    data = unit.model_dump(mode="json")
    data.pop("level")
    assert ExperienceUnit.model_validate(data).level == 1  # units stored before levels
    assert unit.model_copy(update={"level": 2}).content_hash() == unit.content_hash()


def test_abstraction_adds_a_level_two_parent_and_keeps_its_members(store, repair_trajectory):
    units = members(store, repair_trajectory)
    ids = [u.id for u in units]
    plan = maintainer(store, reply(ids)).abstract(1)
    assert plan.notes == []
    assert [d.operation for d in plan.decisions] == ["abstract", "admit"]

    parent = store.get_unit(plan.decisions[0].unit_id)
    assert parent.level == 2 and parent.status == "admitted"
    assert parent.formed_by == "abstraction" and parent.task_family == "python-test-repair"
    assert parent.guidance_text().startswith(ABSTRACT)
    assert parent.evidence and all(e.derived for e in parent.evidence)
    assert [h.operation for h in store.history(parent.id)][:1] == ["abstract"]
    for u in units:
        kept = store.get_unit(u.id)
        assert kept.status == "admitted" and kept.version == u.version
        assert kept.guidance == u.guidance and kept.level == 1
        assert [r.dst for r in store.relations(u.id, types=["specializes"])] == [parent.id]

    # Members with a parent are not abstracted again.
    again = maintainer(store).abstract(1)
    assert again.decisions == [] and "no group" in again.notes[0]


def test_level_two_units_abstract_to_level_three(store, repair_trajectory):
    units = members(store, repair_trajectory, level=2)
    ids = [u.id for u in units[:2]]
    plan = maintainer(store, reply(ids)).abstract(2, ids)
    assert plan.notes == []
    parent = store.get_unit(plan.decisions[0].unit_id)
    assert parent.level == 3 and parent.status == "admitted"


def test_dry_run_writes_nothing(store, repair_trajectory):
    units = members(store, repair_trajectory)
    plan = maintainer(store, reply([u.id for u in units])).abstract(1, dry_run=True)
    assert [d.operation for d in plan.decisions] == ["abstract", "admit"]
    assert store.get_unit(plan.decisions[0].unit_id) is None
    assert all(store.relations(u.id, types=["specializes"]) == [] for u in units)


def test_unchecked_abstractions_are_not_kept(store, repair_trajectory):
    units = members(store, repair_trajectory)
    ids = [u.id for u in units]
    cases = {
        "at least two members": reply(ids[:1]),
        "outside the group": reply([*ids[:2], "exp_unknown"]),
        "no stated instantiation": reply(ids, instances={ids[0]: "a case"}),
        "near-duplicate of member": reply(ids, text=MEMBERS[0][0]),
        "missing analysis": reply(ids, analysis=""),
        "no usable abstraction": "not json",
    }
    for expected, answer in cases.items():
        plan = maintainer(store, answer).abstract(1, ids)
        assert plan.decisions == [], expected
        assert expected in " ".join(plan.notes), (expected, plan.notes)
    assert [u.level for u in store.list_units()] == [1, 1, 1]


def test_only_units_of_the_requested_level_are_abstracted(store, repair_trajectory):
    units = members(store, repair_trajectory)
    other = store.get_unit(units[2].id).model_copy(update={"level": 2})
    store.put_unit(other)
    plan = maintainer(store).abstract(1, [u.id for u in units])
    assert plan.decisions == [] and other.id in plan.notes[0]
    assert maintainer(store).abstract(1).notes == [
        "no group of related level 1 units to abstract"
    ]


def test_a_duplicate_abstraction_is_absorbed_into_the_existing_parent(store, repair_trajectory):
    units = members(store, repair_trajectory)
    existing = admit(store, env_check_lesson(repair_trajectory.id).model_copy(
        update={
            "guidance": Lesson(text=ABSTRACT, analysis=ANALYSIS),
            "conditions": Conditions(when=WHEN),
            "goal": "decide what to fix when tests fail to import",
            "level": 2,
        }
    ))
    ids = [u.id for u in units]
    plan = maintainer(store, reply(ids)).abstract(1, ids)
    assert [(d.operation, d.target_id) for d in plan.decisions] == [("abstract", existing.id)]
    assert store.get_unit(plan.decisions[0].unit_id) is None
    for u in units:
        assert [r.dst for r in store.relations(u.id, types=["specializes"])] == [existing.id]


def test_levels_are_never_merged_or_one_region(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    child = admit(store, env_check_lesson(repair_trajectory.id))
    parent = admit(store, env_check_lesson(repair_trajectory.id).model_copy(
        update={"id": "exp_parent", "level": 2}
    ))
    store.add_relation(Relation(type="similar_to", src=child.id, dst=parent.id, check="declared"))
    store.add_relation(Relation(type="specializes", src=child.id, dst=parent.id, check="declared"))
    m = Maintainer(store, EMBEDDER, policy=MaintenancePolicy(
        review_failures=False, protect_coverage=False, region_min_units=2, region_refinements=0
    ))
    assert m.plan().decisions == []
    # A candidate equal to a level 1 unit is a duplicate only at its own level.
    candidate = env_check_lesson(repair_trajectory.id).model_copy(update={"level": 2})
    assert m._admission(candidate).operation == "absorb"
    assert m._admission(candidate).target_id == parent.id
    store.put_unit(store.get_unit(parent.id).model_copy(update={"status": "retired"}))
    assert m._admission(candidate).operation == "admit"


def test_retiring_the_parent_leaves_members_free_to_abstract_again(store, repair_trajectory):
    units = members(store, repair_trajectory)
    plan = maintainer(store, reply([u.id for u in units])).abstract(1)
    parent_id = plan.decisions[0].unit_id
    Maintainer(store, EMBEDDER).retire(parent_id, "too vague")
    assert {store.get_unit(u.id).status for u in units} == {"admitted"}
    m = maintainer(store)
    from agentexp.maintenance.abstraction import find_groups

    assert find_groups(m, 1) == [sorted(u.id for u in units)]


def test_sweep_abstracts_only_when_enabled(store, repair_trajectory):
    units = members(store, repair_trajectory)
    ids = [u.id for u in units]
    assert not any(
        d.operation == "abstract" for d in maintainer(store, reply(ids)).plan().decisions
    )
    plan = maintainer(store, reply(ids), abstract_levels=True).maintain()
    assert [d.operation for d in plan.decisions] == ["abstract", "admit"]
    assert store.get_unit(plan.decisions[0].unit_id).level == 2


def test_cli_abstract_and_list_by_level(tmp_path, repair_trajectory, monkeypatch):
    db = str(tmp_path / "x.db")
    store = SQLiteGraphStore(db)
    ids = [u.id for u in members(store, repair_trajectory)]
    store.close()
    monkeypatch.setattr(cli, "_llm", lambda spec: ScriptedLLM([reply(ids)] * 2))
    runner = CliRunner()

    def invoke(*args):
        result = runner.invoke(app, list(args))
        assert result.exit_code == 0, result.output
        return result.output

    out = invoke("abstract", "--db", db, "--llm", "scripted", "--embedder", "bm25", "--dry-run")
    assert "abstracts 3 level 1 units" in out and "dry run" in out
    invoke("abstract", "--db", db, "--llm", "scripted", "--embedder", "bm25")
    listed = invoke("list", "--db", db, "--level", "2").strip().splitlines()
    assert len(listed) == 1 and "  L2  " in listed[0]
    assert len(invoke("list", "--db", db, "--level", "1").strip().splitlines()) == 3
