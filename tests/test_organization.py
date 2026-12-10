from helpers import EMBEDDER, admit, env_check_lesson

from agentexp.formation import form
from agentexp.model import Conditions, ExperienceUnit, Lesson
from agentexp.organization import index_unit, link_provenance, link_similar


def test_index_unit_creates_task_condition_symptom_and_guidance_keys(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    fix = next(u for u in form(repair_trajectory).units if u.types == ["corrective"])
    store.put_unit(fix)
    index_unit(store, EMBEDDER, fix)
    keys = {k.kind: k for k in store.keys(fix.id)}
    assert set(keys) == {"goal", "guidance", "condition", "task", "symptom"}
    assert keys["goal"].text == fix.goal
    assert keys["symptom"].text == "ModuleNotFoundError: No module named 'requests'"
    assert keys["task"].text == repair_trajectory.task
    assert all(k.vector for k in keys.values())


def test_authored_units_are_indexed_by_guidance_and_conditions(store):
    unit = ExperienceUnit(
        guidance=Lesson(text="Run linters before committing."),
        conditions=Conditions(when="before a commit"),
        origin="human_authored",
    )
    store.put_unit(unit)
    index_unit(store, EMBEDDER, unit)
    assert {k.kind for k in store.keys(unit.id)} == {"guidance", "condition"}


def test_link_provenance_adds_derived_from_once(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    link_provenance(store, unit)
    link_provenance(store, unit)
    [rel] = store.relations(unit.id, types=["derived_from"])
    assert rel.dst == repair_trajectory.id and rel.check == "observed"


def test_link_similar_connects_near_duplicates_only(store, repair_trajectory):
    a = admit(store, env_check_lesson(repair_trajectory.id))
    b = env_check_lesson(repair_trajectory.id)
    store.put_unit(b)
    index_unit(store, EMBEDDER, b)
    other = ExperienceUnit(
        guidance=Lesson(text="Pin the flask version in production deployments."),
        conditions=Conditions(when="deploying"),
    )
    store.put_unit(other)
    index_unit(store, EMBEDDER, other)
    assert [r.dst for r in link_similar(store, b)] == [a.id]
    assert link_similar(store, other) == []
    assert store.relations(b.id, types=["similar_to"])[0].check == "similarity"
    store.put_unit(b.model_copy(update={"status": "admitted"}))
    assert link_similar(store, a) == []  # b -> a already links the pair


def test_decision_guide_and_exclusions_are_delivered_but_not_keyed(store):
    from agentexp.model import Condition
    from agentexp.organization import index_keys

    unit = ExperienceUnit(
        guidance=Lesson(
            text="Install the declared dependencies.",
            analysis="The package is declared but missing.",
            decision_guide="Weigh the trade-off between alternatives.",
        ),
        conditions=Conditions(
            when="ModuleNotFoundError",
            items=[
                Condition(kind="environment", statement="offline mirror only", excludes=True),
                Condition(kind="tool", statement="pip is available", key="tool:pip"),
            ],
        ),
    )
    keys = {k.kind: k.text for k in index_keys(store, None, unit)}
    assert "missing" in keys["guidance"] and "trade-off" not in keys["guidance"]
    assert "pip is available" in keys["condition"] and "offline" not in keys["condition"]
    assert "How to decide: Weigh the trade-off" in unit.guidance_text()
