"""Projects: sessions and experience grouped by project. A consultation in a project ranks
that project's experience first, then general experience, then other projects'."""

import sqlite3

from helpers import admit

from agentexp import ExperienceLibrary
from agentexp.maintenance.maintainer import _absorb
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Project,
    Session,
    Step,
    Trajectory,
)
from agentexp.store import SQLiteGraphStore
from agentexp.store.sqlite import SCHEMA_VERSION
from agentexp.utilization import Context, Query, Retriever, Selector, scope_of

TASK = "Make the failing tests of the inventory service pass"


def lesson(text: str, project: str | None = None, **kw) -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Lesson(text=text),
        conditions=Conditions(when="tests fail on a missing module"),
        project=project,
        **kw,
    )


def same_text(store, *projects):
    """Equally relevant units, one per project (``None`` for general)."""
    return {
        p: admit(store, lesson("When the inventory service tests fail, install the declared "
                               "dependencies before editing code.", p))
        for p in projects
    }


# --- store ------------------------------------------------------------------------------------


def test_projects_and_sessions_are_stored():
    store = SQLiteGraphStore(":memory:")
    project = Project(name="inventory", description="the inventory service")
    store.put_project(project)
    assert store.get_project(project.id) == project
    assert [p.name for p in store.list_projects()] == ["inventory"]

    inside = Session(project=project.id, title="first", turns=[{"id": "cmp_1", "task": TASK}])
    outside = Session(title="loose")
    store.put_session(inside)
    store.put_session(outside)
    assert store.get_session(inside.id).turns == [{"id": "cmp_1", "task": TASK}]
    assert [s.id for s in store.list_sessions(project=project.id)] == [inside.id]
    assert [s.id for s in store.list_sessions(unscoped=True)] == [outside.id]
    assert {s.id for s in store.list_sessions()} == {inside.id, outside.id}

    store.delete_session(outside.id)
    store.delete_project(project.id)
    assert store.get_session(outside.id) is None and store.list_projects() == []


def test_a_version_3_library_opens_with_general_units(tmp_path):
    path = tmp_path / "old.db"
    store = SQLiteGraphStore(path)
    unit = lesson("Install the declared dependencies.")
    store.put_unit(unit)
    store.close()
    conn = sqlite3.connect(path)
    conn.execute("DROP TABLE projects")
    conn.execute("DROP TABLE sessions")
    raw = conn.execute("SELECT data FROM units").fetchone()[0].replace(', "project": null', "")
    conn.execute("UPDATE units SET data = ?", (raw,))
    conn.execute("UPDATE meta SET value = '3' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    store = SQLiteGraphStore(path)
    assert store.get_meta("schema_version") == SCHEMA_VERSION
    assert store.get_unit(unit.id).project is None
    assert store.list_projects() == [] and store.list_sessions() == []


# --- formation and import ------------------------------------------------------------------


def test_units_formed_in_a_project_belong_to_it(repair_trajectory):
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("shop-api")
    result = lib.form(repair_trajectory.model_copy(update={"project": project.id}))
    assert result.units
    assert {lib.get(u.id).project for u in result.units} == {project.id}


def test_an_imported_pack_is_scoped_unless_its_units_carry_a_project(tmp_path):
    source = ExperienceLibrary.open(":memory:")
    elsewhere = source.create_project("elsewhere")
    general = admit(source.store, lesson("A general lesson."))
    scoped = admit(source.store, lesson("A scoped lesson.", elsewhere.id))
    pack = tmp_path / "pack.jsonl"
    source.export_pack(pack)

    target = ExperienceLibrary.open(":memory:")
    mine = target.create_project("mine")
    target.import_pack(pack, project=mine.id)
    assert target.get(general.id).project == mine.id
    assert target.get(scoped.id).project == elsewhere.id


# --- utilization --------------------------------------------------------------------------


def test_scope_ranks_own_project_then_general_then_other(store):
    units = same_text(store, "proj_a", None, "proj_b")
    candidates = Retriever(store, None, project="proj_a").retrieve(Query(task=TASK))
    selection = Selector(store, max_units=3, explore_every=0).select(
        candidates, Context(project="proj_a")
    )
    assert [s.unit.id for s in selection.items] == [
        units["proj_a"].id,
        units[None].id,
        units["proj_b"].id,
    ]
    assert [s.scope for s in selection.items] == ["project", "general", "other"]


def test_outside_any_project_general_experience_ranks_first(store):
    units = same_text(store, "proj_a", None)
    candidates = Retriever(store, None).retrieve(Query(task=TASK))
    selection = Selector(store, max_units=2, explore_every=0).select(candidates, Context())
    assert selection.items[0].unit.id == units[None].id
    assert scope_of(units["proj_a"], None) == "other"


def test_scope_ranks_but_never_excludes(store):
    units = same_text(store, "proj_b")
    candidates = Retriever(store, None, project="proj_a").retrieve(Query(task=TASK))
    selection = Selector(store, explore_every=0).select(candidates, Context(project="proj_a"))
    assert [s.unit.id for s in selection.items] == [units["proj_b"].id]


def test_the_projects_own_units_enter_a_full_pool(store):
    for i in range(6):
        admit(store, lesson(f"Inventory service tests fail: install dependencies, variant {i}.",
                            "proj_b"))
    own = admit(store, lesson("Inventory tests: check the lock file.", "proj_a"))
    retriever = Retriever(store, None, pool_size=3, project="proj_a")
    assert own.id in [c.unit.id for c in retriever.retrieve(Query(task=TASK))]
    unscoped = Retriever(store, None, pool_size=3)
    assert len(unscoped.retrieve(Query(task=TASK))) == 3


def test_a_consultation_records_its_project():
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("inventory")
    unit = admit(lib.store, lesson("Install the declared dependencies first.", project.id))
    guidance = lib.utilize(TASK, context=Context(project=project.id))
    assert guidance.items[0].unit_id == unit.id and guidance.items[0].scope == "project"
    assert lib.store.get_usage(guidance.usage_id).project == project.id


def test_an_episode_in_a_project_scopes_its_trajectory():
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("inventory")
    with lib.episode(TASK, context=Context(project=project.id), mode="frozen") as ep:
        ep.record(Step(action="pytest", error="ModuleNotFoundError"))
        trajectory = ep.finish("failure")
    assert trajectory.project == project.id


# --- maintenance ---------------------------------------------------------------------------


def _evidenced(project, trajectory_id):
    return lesson("Install the declared dependencies.", project).model_copy(
        update={"evidence": [EvidenceRef(trajectory_id=trajectory_id, step_span=(0, 0))]}
    )


def test_merging_within_a_project_keeps_it_and_across_projects_makes_it_general():
    a1, a2, b = _evidenced("proj_a", "t1"), _evidenced("proj_a", "t2"), _evidenced("proj_b", "t3")
    assert _absorb(a1, a2).project == "proj_a"
    assert _absorb(a1, b).project is None
    assert _absorb(lesson("x"), a1).project is None


def test_rescoping_is_versioned_and_can_be_rolled_back():
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("inventory")
    unit = admit(lib.store, lesson("Install the declared dependencies.", origin="human_authored"))
    scoped = lib.set_project(unit.id, project.id)
    assert scoped.project == project.id and scoped.version == unit.version + 1
    assert lib.store.history(unit.id)[-1].operation == "rescope"
    assert lib.rollback(unit.id, unit.version).project is None


def test_deleting_a_project_makes_its_units_general_and_frees_its_sessions():
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("inventory")
    unit = admit(lib.store, lesson("Install the declared dependencies.", project.id))
    session = Session(project=project.id, title="s")
    lib.store.put_session(session)
    lib.delete_project(project.id)
    assert lib.get(unit.id).project is None
    assert lib.store.history(unit.id)[-1].operation == "rescope"
    assert lib.store.get_session(session.id).project is None
    assert lib.projects() == []


def test_a_project_is_found_by_id_or_name():
    lib = ExperienceLibrary.open(":memory:")
    project = lib.create_project("inventory")
    assert lib.project(project.id) == project == lib.project("inventory")
    assert lib.project("nothing") is None


def test_trajectories_default_to_no_project():
    assert Trajectory(task="t").project is None
