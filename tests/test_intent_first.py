import json
import sqlite3

import pytest

from agentexp import Conditions, ExperienceLibrary, ExperienceUnit, IntentProfile, Lesson
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Condition, Review
from agentexp.multi import LibraryConfig, LibraryManager
from agentexp.organization.keys import index_unit
from agentexp.store.sqlite import SQLiteGraphStore
from agentexp.store.upgrade import upgrade
from agentexp.utilization.context import Context, understand


def profile(variable="format"):
    return IntentProfile(subject="chart", operation="choose", decision_variable=variable, version=2)


def add(lib, uid="a", text="Use SVG", conditions=None, intent=True):
    unit = ExperienceUnit(
        id=uid,
        status="admitted",
        intent=profile() if intent else None,
        goal="chart format",
        guidance=Lesson(text=text),
        conditions=Conditions(when="export", items=conditions or []),
    )
    lib.store.put_unit(unit)
    index_unit(lib.store, lib.embedder, unit)
    return unit


def test_upgrade_hash_preservation_idempotency_and_future_guard(tmp_path):
    path = tmp_path / "copy.db"
    with ExperienceLibrary.open(path) as lib:
        u = add(lib, intent=False)
        lib.store.set_meta("schema_version", "10")
        lib.store.put_review(
            Review(unit_id=u.id, unit_version=1, score=4, content_hash=u.content_hash())
        )
        lib.store.put_intent(
            u.id, profile().model_copy(update={"source_hash": IntentProfile.fingerprint(u)}), None
        )
    assert upgrade(path)["counts"]["promotable"] == 1
    with ExperienceLibrary.open(path) as lib:
        assert not lib.get("a").intent and lib.store.get_meta("schema_version") == "10"
    assert upgrade(path, apply=True)["counts"]["promoted"] == 1
    assert "promoted" not in upgrade(path, apply=True)["counts"]
    with ExperienceLibrary.open(path) as lib:
        assert lib.review_of("a").score == 4
        assert lib.get("a").version == 1
        assert lib.get("a").intent.text() == "chart choose format"
        lib.edit_intent("a", profile("resolution"), version=1)
        assert not lib.review_of("a")
        assert lib.store.get_intent("a").decision_variable == "resolution"
        with pytest.raises(ValueError, match="stale"):
            lib.edit_intent("a", profile(), version=1)
        assert lib.rollback("a", 1).intent.decision_variable == "format"
        assert lib.review_of("a").score == 4
        lib.store.set_meta("schema_version", "12")
    with pytest.raises(ValueError, match="unsupported"):
        SQLiteGraphStore(path)
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone() == ("12",)


def test_atomic_projection_and_independent_labels(tmp_path):
    with ExperienceLibrary.open(tmp_path / "test.db", intent_first=True) as lib:
        unit = add(lib)
        point = lib.decision_point_for(unit.id)
        lib.rename_decision_point(point.id, "graphics encoding")
        assert lib.get(unit.id) == unit
        assert lib.search_decision_points("chart")[0][0].goal == "graphics encoding"
        assert lib.inspect("chart").guidance.items[0].goal == profile().text()
        with pytest.raises(RuntimeError), lib.store.transaction():
            lib.edit_intent("a", profile("color"), version=1)
            raise RuntimeError()
        assert lib.store.get_intent("a") == profile()
        lib.retire("a", "old")
        assert not lib.search("chart")
        lib.rollback("a", 1)
        assert lib.decision_point_for("a").goal == "graphics encoding"
        assert lib.store.get_intent("a") == profile()
        assert lib.search("chart")
        lib.export_pack(tmp_path / "out.jsonl")
        with ExperienceLibrary.open(":memory:") as other:
            other.import_pack(tmp_path / "out.jsonl")
            assert other.get("a").intent == profile()
            assert not other.store.get_intent("a")


@pytest.mark.parametrize("response", ["malformed", "{}", '{"demands":[]}'])
def test_online_fallback_one_call(response):
    llm = ScriptedLLM([response])
    with ExperienceLibrary.open(":memory:", llm=llm, intent_first=True) as lib:
        add(lib)
        assert lib.inspect("chart").guidance.items
        lib.inspect("compare chart and print", points=["chart"])
        assert not llm.calls
        result = lib.inspect("compare chart and print")
        assert result.guidance.items and not result.query.points
        assert len(llm.calls) == 1


def test_constraints_and_unknown_conditions():
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "demands": [
                        dict(
                            subject="chart",
                            operation="choose",
                            decision_variable="format",
                            constraints=["no cloud"],
                        )
                    ]
                }
            )
        ]
    )
    assert understand("compare chart", llm).reason == "ungrounded"
    req = Condition(kind="tool", statement="requires print", key="tool:print")
    blocked = Condition(
        kind="task", statement="offline", key="fact:offline", essential=False, excludes=True
    )
    with ExperienceLibrary.open(":memory:", intent_first=True) as lib:
        add(lib, "a", conditions=[req])
        add(lib, "b", "Use PDF", conditions=[blocked])
        packet = lib.inspect("chart", context=Context(facts={"offline": True})).guidance
        assert packet.unit_ids() == ["a"]
        assert "requires print" in packet.render()
        none = lib.inspect("chart", context=Context(facts={"offline": True}, tools=[]))
        assert none.selection.decision == "none" and none.selection.searches == 1


def test_scoped_members_and_one_federated_plan():
    llm = ScriptedLLM([json.dumps({"demands": [profile().semantic_fields()]})])
    libs = {k: ExperienceLibrary.open(":memory:", intent_first=True, llm=llm) for k in "ab"}
    manager = LibraryManager(
        [LibraryConfig(id=k, name=k, path=f"{k}.db") for k in libs], default_id="a", opened=libs
    )
    try:
        for k, lib in libs.items():
            add(lib, "same", "Use format " + k)
        result = manager.consult_inspected(["a", "b"], "compare chart and export")
        assert len(llm.calls) == 1 and result.query.points
        assert {s.library_id for s in result.guidance.items} == {"a", "b"}
        for lib in libs.values():
            assert lib.store.list_usage()[0].supplied == ["same"]
    finally:
        manager.close_all()


def test_web_plans_once_and_never_checks_an_answer():
    from fastapi.testclient import TestClient

    from agentexp.web import create_app

    class Search:
        name = "fake"

        def search(self, query, max_results=5):
            return []

    llm = ScriptedLLM(["bad plan", "answer one", "answer two"])
    with ExperienceLibrary.open(":memory:", intent_first=True, llm=llm) as lib:
        add(lib)
        with TestClient(create_app(lib, llm, provider="scripted", search=Search())) as web:
            reply = web.post(
                "/api/compare", json={"task": "compare chart and export", "staged": True}
            )
            assert reply.status_code == 200, reply.text
            assert len(llm.calls) == 3
            assert reply.json()["right"]["trace"]["analysis"]["mode"] == "intent_first"


def test_rejected_can_be_backfilled_without_joining_retrieval():
    payload = dict(items=[dict(ref=1, **profile().semantic_fields())])
    llm = ScriptedLLM([json.dumps(payload)])
    with ExperienceLibrary.open(":memory:", llm=llm, intent_first=True) as lib:
        u = ExperienceUnit(
            status="rejected",
            guidance=Lesson(text="bad advice"),
            conditions=Conditions(when="export"),
        )
        lib.store.put_unit(u)
        assert lib.prepare_intents().considered == 0
        report = lib.prepare_intents(include_inactive=True, dry_run=False)
        assert report.inactive == 1 and not report.indexed
        assert lib.get(u.id).status == "rejected" and lib.get(u.id).intent
        assert not lib.store.get_intent(u.id) and not lib.search("chart")
        assert not lib.prepare_intents(include_inactive=True, dry_run=False).profiles


def test_pending_and_prepared_members_share_vector_recall():
    class Encoder:
        name = "unit-test"

        def embed(self, texts):
            return [[1, 0] for _ in texts]

    with ExperienceLibrary.open(":memory:", intent_first=True, embedder=Encoder()) as lib:
        add(lib, "pending", intent=False)
        add(lib, "ready")
        assert {c.unit.id for c in lib.search("different vocabulary")} == {"pending", "ready"}
        assert [r[0] for r in lib.store.search_independent("different", [1, 0])] == ["ready"]
        lib.retire("pending", "withdrawn")
        assert [c.unit.id for c in lib.search("different vocabulary")] == ["ready"]


def test_same_legacy_hint_different_variables():
    with ExperienceLibrary.open(":memory:", intent_first=True) as lib:
        a = add(lib)
        b = a.model_copy(update={"id": "b", "intent": profile("resolution")})
        lib.store.put_unit(b)
        index_unit(lib.store, None, b)
        assert lib.decision_point_for("a") != lib.decision_point_for("b")
        with pytest.raises(ValueError, match="stale"):
            lib.rename_decision_point(lib.decision_point_for("a").id, "x", version=2)


def test_semantic_hash_excludes_index_metadata_and_parent():
    with ExperienceLibrary.open(":memory:") as lib:
        unit = add(lib)
        metadata = unit.intent.model_copy(update={"source_hash": "other", "version": 1})
        assert (
            unit.content_hash()
            == unit.model_copy(update={"goal": "shared", "intent": metadata}).content_hash()
        )
        assert (
            unit.content_hash()
            != unit.model_copy(update={"intent": profile("resolution")}).content_hash()
        )


def test_rule_formers_supply_intent_without_revealing_the_fix(repair_trajectory):
    from agentexp.formation import form
    from agentexp.model import Procedure

    units = form(repair_trajectory).units
    assert {u.form for u in units} >= {"trajectory", "semantic"}
    for u in units:
        assert u.intent and "pip install" not in u.intent.text()
    with ExperienceLibrary.open(":memory:", intent_first=True) as lib:
        lib.store.put_trajectory(repair_trajectory)
        for u in units:
            u.status = "admitted"
            lib.store.put_unit(u)
            index_unit(lib.store, None, u)
            assert lib.store.get_intent(u.id) == u.intent
        proc = ExperienceUnit(
            status="admitted",
            guidance=Procedure(name="render", steps=["print"]),
            conditions=Conditions(when="export"),
            intent=profile(),
        )
        lib.store.put_unit(proc)
        index_unit(lib.store, None, proc)
        assert lib.decision_point_for(proc.id).goal == proc.intent.text()
        assert any(c.unit.id == proc.id for c in lib.search("chart"))
        result = lib.inspect("test", history=repair_trajectory.steps[:2])
        assert result.query.symptoms and result.candidates


def test_version_guard_before_ddl_and_pending_report(tmp_path):
    path = tmp_path / "old.db"
    with ExperienceLibrary.open(path) as lib:
        add(lib, intent=False)
        lib.store.set_meta("schema_version", "10")
    r = upgrade(path, apply=True)
    assert r["failures"] == {"a": "missing_projection"}
    with ExperienceLibrary.open(path) as lib:
        assert lib.store.get_meta("schema_version") == "10"
        assert lib.get("a").status == "admitted"
        with pytest.raises(ValueError, match="embedder"):
            upgrade(path, apply=True, model="wrong")


def test_web_member_and_node_edits_are_distinct():
    from fastapi.testclient import TestClient

    from agentexp.web import create_app

    with ExperienceLibrary.open(":memory:", intent_first=True) as lib:
        u = add(lib)
        with TestClient(create_app(lib, ScriptedLLM([]), provider="scripted")) as web:
            point = web.get("/api/units/a").json()["decision_point"]
            url = "/api/decisions/" + point["id"]
            patch = {"goal": "shared", "version": point["version"]}
            assert web.patch(url, json=patch).status_code == 200
            assert web.patch(url, json=patch).status_code == 409
            assert lib.get("a") == u
            r = web.patch(
                "/api/units/a/intent",
                json={"version": u.version, "intent": profile("resolution").model_dump()},
            )
            assert r.status_code == 200
            assert lib.decision_point_for("a").goal == "shared"
            assert lib.get("a").intent.decision_variable == "resolution"


def test_invalid_formation_intent_does_not_drop_other_fields():
    from agentexp.formation.base import ReasonedOut

    draft = ReasonedOut(goal="chart", intent={"subject": "bad"})
    assert draft.intent is None and draft.goal == "chart"
    valid = ReasonedOut(intent={**profile().semantic_fields(), "source_hash": "invented"})
    assert valid.intent == profile()


def test_repair_missing_vectors_from_persisted_intent_without_llm():
    class Encoder:
        name = "local"

        def embed(self, texts):
            return [[1, 0] for _ in texts]

    with ExperienceLibrary.open(":memory:", embedder=Encoder()) as lib:
        u = add(lib)
        lib.store.put_intent(u.id, u.intent, None)
        assert lib.prepare_intents(dry_run=False).indexed == 1
        assert lib.get(u.id) == u
        assert lib.store.intent_vector(u.id, u.intent.text()) == [1, 0]
        assert lib.prepare_intents(dry_run=False).indexed == 0
