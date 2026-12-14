import json
import sqlite3

import pytest
from typer.testing import CliRunner

from agentexp import Conditions, ExperienceLibrary, ExperienceUnit, Lesson, cli
from agentexp.llm.base import ScriptedLLM
from agentexp.store import IndexKey
from agentexp.store.sqlite import SQLiteGraphStore
from agentexp.utilization.context import Query
from agentexp.utilization.retrieval import Retriever


class RecordingEmbedder:
    name = "recording"

    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts.extend(texts)
        return [[1.0, 0.0] if t == "chart format" else [0.0, 1.0] for t in texts]


def add(store, uid, goal="chart format", **kwargs):
    unit = ExperienceUnit(
        id=uid,
        status="admitted",
        goal=goal,
        guidance=Lesson(text="Export the plot"),
        conditions=Conditions(when="printing"),
        **kwargs,
    )
    store.put_unit(unit)
    key = IndexKey(kind="goal", text=goal, vector=[1.0, 0.0])
    store.put_keys(uid, [key, IndexKey(kind="condition", text="printing", vector=[0.0, 1.0])])
    return key


def test_points_have_one_physical_index_and_expand_before_cutoff(tmp_path):
    path = tmp_path / "nodes.db"
    embedder = RecordingEmbedder()
    with ExperienceLibrary.open(path, embedder=embedder, llm=ScriptedLLM([])) as lib:
        store = lib.store
        add(store, "a")
        add(store, "b")
        add(store, "c", project="x")
        add(store, "d", granularity="step")
        report = lib.normalize_goals()
        assert report.decision_points == 3 and report.linked_units == 0
        assert not lib.decision_points()
        assert lib.normalize_goals(dry_run=False).linked_units == 4
        assert lib.normalize_goals(dry_run=False).linked_units == 0
        a = lib.decision_point_for("a")
        assert a == lib.decision_point_for("b")
        assert lib.decision_members(a.id) == ["a", "b"]
        assert len(lib.decision_points()) == 3
        assert store.get_unit(a.id) is None
        assert store._conn.execute("SELECT COUNT(*) FROM keys WHERE kind='goal'").fetchone() == (3,)
        assert store._conn.execute(
            "SELECT COUNT(*) FROM keys_fts WHERE kind='goal'"
        ).fetchone() == (3,)
        embedder.texts.clear()
        lib.reindex()
        assert embedder.texts.count("chart format") == 3
        assert store._conn.execute("SELECT COUNT(*) FROM keys WHERE kind='goal'").fetchone() == (3,)
    with ExperienceLibrary.open(path, embedder=embedder) as lib:
        store = lib.store
        assert store.get_decision_point(a.id) == a
        assert {i for i, _ in store.search_vectors([1.0, 0.0])} == set("abcd")
        assert {i for i, _ in store.search_lexical("chart format")} == set("abcd")
        assert len(store.search_lexical("chart", limit=1)) == 1
        assert not store.search_lexical("chart", kind_weights={"goal": 0})
    result = CliRunner().invoke(cli.app, ["decision-points", "--db", str(path), "--unit-id", "b"])
    assert result.exit_code == 0
    assert json.loads(result.stdout) == [{**a.model_dump(), "members": ["a", "b"]}]


def test_partial_run_keeps_the_label_of_an_existing_shared_node(tmp_path):
    llm = ScriptedLLM(
        [
            json.dumps({"items": [{"ref": 1, "shared_goal": "new label"}]}),
            json.dumps({"items": [{"ref": 1, "details": []}]}),
        ]
    )
    with ExperienceLibrary.open(tmp_path / "n.db", embedder=RecordingEmbedder(), llm=llm) as lib:
        for uid in ("a", "b"):
            add(lib.store, uid)
        lib.normalize_goals(dry_run=False)
        add(lib.store, "c", "export format")
        lib.normalize_goals(unit_ids=["a", "c"], dry_run=False)
        assert len(lib.decision_points()) == 1
        assert lib.decision_point_for("c").goal == "chart format"
        assert lib.decision_members(lib.decision_point_for("a").id) == ["a", "b", "c"]


def test_node_and_condition_match_dedup_and_rerank(store):
    for uid in ("a", "b"):
        key = add(store, uid)
        point = store.bind_decision_point(uid, key)
    store.put_keys(
        "b",
        [
            *store.keys("b"),
            IndexKey(kind="condition", text="raster", vector=[0.9, 0.1]),
            IndexKey(kind="goal", text="obsolete", vector=[1.0, 0.0]),
        ],
    )
    assert not store.search_lexical("obsolete")
    assert [i for i, _ in store.search_vectors([1.0, 0.0])] == ["b", "a"]
    assert [i for i, _ in store.search_lexical("raster")] == ["b"]
    assert store.search_vectors([1.0, 0.0], limit=1) == [("b", 1.0)]
    with pytest.raises(ValueError):
        store.delete_keys(point.id)
    with pytest.raises(ValueError):
        store.put_keys(point.id, [])


def test_decision_fusion_combines_member_fields_before_cutoff(store):
    for uid in ("a", "b"):
        point = store.bind_decision_point(uid, add(store, uid))
    store.put_keys(
        "b",
        [
            IndexKey(kind="condition", text="web", vector=[5.0, 0.0]),
            IndexKey(kind="guidance", text="export", vector=[0.0, 1.0]),
        ],
    )
    vector = [1.0, 0.0]
    assert store.search_decision_vectors(vector, nodes=True) == [(point.id, 1.0)]
    hits = store.search_decision_vectors(vector)
    assert [uid for uid, _ in hits] == ["b", "a"]
    assert hits[0][1] == pytest.approx(3.05 / 4.05)
    assert hits[1][1] == pytest.approx(2 / 3.05)
    assert store.search_decision_vectors(vector, condition_weight=0, limit=1) == [("a", 1)]
    ret = Retriever(store, RecordingEmbedder(), decision_fusion=True, pool_size=1)
    assert ret.retrieve(Query(task="chart format"))[0].unit.id == "b"
    assert store.search_decision_vectors([0.0, 0.0]) == []
    assert store.search_decision_vectors([1.0]) == []
    assert Retriever(store, None, decision_fusion=True).retrieve(Query(task="chart"))


def test_binding_preserves_member_postings_in_warm_index(store):
    local = add(store, "u")
    sql = "SELECT seq,vector FROM keys WHERE unit_id='u' AND kind='condition'"
    before = store._conn.execute(sql).fetchone()
    assert store.search_vectors([1, 0]) == [("u", 1.0)]
    store.bind_decision_point("u", local)
    assert store._conn.execute(sql).fetchone() == before
    assert store.search_vectors([0, 1]) == [("u", 1.0)]
    assert store.search_lexical("printing")[0][0] == "u"
    assert store.search_vectors([1, 0], kind_weights={"goal": 0}) == [("u", 0.0)]


def test_decision_cache_tracks_rollbacks_and_other_connections(tmp_path):
    path = tmp_path / "test.db"
    with ExperienceLibrary.open(path) as lib:
        store = lib.store
        pid = store.bind_decision_point("a", add(store, "a")).id
        assert store.search_decision_vectors([1, 0], nodes=True) == [(pid, 1)]
        with pytest.raises(RuntimeError), store.transaction():
            store.delete_keys("a")
            assert not store.search_decision_vectors([1, 0])
            raise RuntimeError()
        assert store.search_decision_vectors([1, 0])[0][0] == "a"
        with ExperienceLibrary.open(path) as other:
            other.store.delete_keys("a")
        assert not store.search_decision_vectors([1, 0], nodes=True)
        assert not store.search_decision_vectors([1, 0])


def test_search_node_and_member_cli(tmp_path, monkeypatch):
    db = str(tmp_path / "nodes.db")
    encoder = RecordingEmbedder()
    with ExperienceLibrary.open(db, embedder=encoder) as lib:
        for uid in ("a", "b"):
            point = lib.store.bind_decision_point(uid, add(lib.store, uid))
        assert lib.search_decision_points("chart format") == [(point, 1)]
        assert not lib.search_decision_points("  ")
        assert not lib.search_decision_points("other")
    monkeypatch.setattr(cli, "_resolved", lambda db, spec: encoder)
    args = ["search", "chart format", "--db", db]
    nodes = CliRunner().invoke(cli.app, [*args, "--nodes"])
    assert nodes.exit_code == 0 and nodes.stdout.count(point.id) == 1
    members = CliRunner().invoke(cli.app, [*args, "--decision-fusion"])
    assert members.exit_code == 0 and len(members.stdout.splitlines()) == 2
    assert point.id not in members.stdout


def test_fts_migration_realigns_gaps_and_isolates_key_replacement(tmp_path):
    path = tmp_path / "old.db"
    with ExperienceLibrary.open(path) as lib:
        add(lib.store, "a")
        add(lib.store, "b", goal="blueprint")
        lib.store.set_meta("schema_version", "8")
    with sqlite3.connect(path) as conn:
        conn.execute("UPDATE keys_fts SET rowid = rowid + 100")
    conn.close()
    store = SQLiteGraphStore(path)
    try:
        store.put_keys("a", [IndexKey(kind="goal", text="selection")])
        assert not store.search_lexical("chart")
        assert store.search_lexical("blueprint")[0][0] == "b"
        store.delete_keys("b")
        assert store.search_lexical("selection")[0][0] == "a"
        assert store._conn.execute(
            "SELECT count(*) FROM keys k JOIN keys_fts f ON f.rowid=k.seq AND f.unit_id=k.unit_id"
        ).fetchone() == (1,)
    finally:
        store.close()


def test_scope_move_retire_purge_and_rollback(store):
    for uid in ("a", "b"):
        key = add(store, uid)
        point = store.bind_decision_point(uid, key)
    assert len(store.search_vectors([1.0, 0.0])) == 2
    with pytest.raises(RuntimeError), store.transaction():
        store.purge_unit("a", "test")
        store.purge_unit("b", "test")
        assert not store.list_decision_points()
        raise RuntimeError()
    assert len(store.search_vectors([1.0, 0.0])) == 2
    a = store.get_unit("a")
    moved = store.update_unit(a.model_copy(update={"project": "q"}), operation="rescope")
    other = store.decision_point_for("a")
    assert other.id != point.id and other.project == "q"
    assert store.decision_members(point.id) == ["b"]
    store.update_unit(moved.model_copy(update={"status": "retired"}), operation="retire")
    assert not store.get_decision_point(other.id)
    assert store.search_lexical("chart")[0][0] == "b"
    store.purge_unit("b", "test")
    assert not store.list_decision_points()
    assert not store.search_lexical("chart")
    assert all(score == 0 for _, score in store.search_vectors([1.0, 0.0]))


def test_changed_goal_detaches_and_legacy_normalized_units_migrate(tmp_path):
    with ExperienceLibrary.open(
        tmp_path / "n.db",
        embedder=RecordingEmbedder(),
        llm=ScriptedLLM([json.dumps({"items": [{"ref": 1, "details": []}]})]),
    ) as lib:
        store = lib.store
        add(store, "a", original_goal="old label")
        store.put_keys(
            "a", [*store.keys("a"), IndexKey(kind="goal", text="old label", vector=[0.0, 1.0])]
        )
        lib.normalize_goals(dry_run=False)
        assert len(lib.decision_points()) == 1
        assert [k.text for k in store.keys("a") if k.kind == "goal"] == [
            "chart format",
        ]
        store.update_unit(lib.get("a").model_copy(update={"goal": "different"}), operation="edit")
        assert not lib.decision_points()
        assert not store.search_lexical("chart")
