from datetime import UTC, datetime, timedelta

from agentexp.model import (
    Conditions,
    ExperienceUnit,
    Lesson,
    Relation,
    Review,
    Trajectory,
    UsageEvent,
)
from agentexp.store import IndexKey, SQLiteGraphStore


def unit(text: str = "Check declared dependencies first.", **kw) -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Lesson(text=text), conditions=Conditions(when="import failure"), **kw
    )


def test_unit_round_trip_writes_history(store: SQLiteGraphStore):
    u = unit()
    store.put_unit(u, operation="insert", reason="formed")
    assert store.get_unit(u.id) == u
    history = store.history(u.id)
    assert [(h.version, h.operation, h.reason) for h in history] == [(1, "insert", "formed")]


def test_updating_a_unit_bumps_its_version(store: SQLiteGraphStore):
    u = unit()
    store.put_unit(u)
    stored = store.update_unit(
        u.model_copy(update={"status": "admitted"}), operation="admit", check_level="support"
    )
    assert stored.version == 2
    assert store.get_unit(u.id).status == "admitted"
    ops = [(h.version, h.operation, h.check_level) for h in store.history(u.id)]
    assert ops == [(1, "insert", "none"), (2, "admit", "support")]
    assert store.history(u.id)[0].snapshot["status"] == "candidate"


def test_list_units_filters_by_status_and_form(store: SQLiteGraphStore):
    a = unit(status="admitted")
    c = unit("other")
    store.put_unit(a)
    store.put_unit(c)
    assert [u.id for u in store.list_units(status="admitted")] == [a.id]
    assert {u.id for u in store.list_units(form="semantic")} == {a.id, c.id}
    assert store.list_units(form="procedural") == []


def test_trajectory_round_trip(store: SQLiteGraphStore, repair_trajectory: Trajectory):
    store.put_trajectory(repair_trajectory)
    assert store.get_trajectory(repair_trajectory.id) == repair_trajectory
    assert [t.id for t in store.list_trajectories()] == [repair_trajectory.id]


def test_unit_facets_mirror_the_units_and_filter_by_status_and_project(
    store: SQLiteGraphStore,
):
    a = store.put_unit(unit("Pin the version.", project="p1", task_family="fam", status="admitted"))
    b = store.put_unit(unit("Read the log first."))
    c = store.put_unit(unit("Retry once.", project="p2", source="doc:Guide"))
    facets = store.unit_facets()
    assert [f.id for f in facets] == [a.id, b.id, c.id]
    fa = facets[0]
    assert (fa.title, fa.status, fa.form, fa.project, fa.task_family) == (
        a.title, "admitted", a.form, "p1", "fam"
    )
    assert fa.reliability == a.reliability.mean and fa.review is None
    assert facets[2].source == "doc:Guide"
    assert [f.id for f in store.unit_facets(status="admitted")] == [a.id]
    assert [f.id for f in store.unit_facets(projects=[None])] == [b.id]
    assert [f.id for f in store.unit_facets(projects=["p2", None])] == [b.id, c.id]


def test_find_units_pages_newest_first_and_matches_text(store: SQLiteGraphStore):
    day = datetime(2026, 1, 1, tzinfo=UTC)
    units = [
        store.put_unit(unit(f"Lesson number {i}.", updated_at=day + timedelta(hours=i)))
        for i in range(5)
    ]
    later = store.update_unit(units[1].model_copy(update={"title": "Renamed"}), operation="edit")
    page, total = store.find_units(limit=2)
    assert total == 5 and [u.id for u in page] == [later.id, units[4].id]
    page, total = store.find_units(limit=10, offset=2)
    assert [u.id for u in page] == [units[3].id, units[2].id, units[0].id]
    found, total = store.find_units(text="NUMBER 3")
    assert total == 1 and found[0].id == units[3].id
    found, total = store.find_units(text="renamed")
    assert [u.id for u in found] == [later.id]


def test_unit_index_follows_writes_that_bypass_it(tmp_path):
    """An older version of the code writes ``units`` without the index: the triggers drop
    the stale row and the next read refills it from the unit."""
    store = SQLiteGraphStore(tmp_path / "lib.db")
    u = store.put_unit(unit("Old text."))
    changed = u.model_copy(update={"title": "Changed", "status": "admitted"})
    store._conn.execute(
        "UPDATE units SET data = ?, status = ? WHERE id = ?",
        (changed.model_dump_json(), "admitted", u.id),
    )
    raw = unit("Inserted raw.")
    store._conn.execute(
        "INSERT INTO units (id, status, form, origin, version, data) VALUES (?, ?, ?, ?, ?, ?)",
        (raw.id, raw.status, raw.form, raw.origin, raw.version, raw.model_dump_json()),
    )
    facets = {f.id: f for f in store.unit_facets()}
    assert (facets[u.id].title, facets[u.id].status) == ("Changed", "admitted")
    assert raw.id in facets
    store._conn.execute("DELETE FROM units WHERE id = ?", (raw.id,))
    assert [f.id for f in store.unit_facets()] == [u.id]
    store.close()


def test_current_review_follows_the_content(store: SQLiteGraphStore):
    u = store.put_unit(unit("Check the lockfile."))

    def review(score: float, content_hash: str) -> Review:
        return Review(unit_id=u.id, unit_version=1, content_hash=content_hash, score=score)

    store.put_review(review(2.0, u.content_hash()))
    store.put_review(review(4.0, u.content_hash()))
    store.put_review(review(5.0, "other"))
    assert store.unit_facets()[0].review == 4.0
    assert store.latest_reviews({u.id: u.content_hash()})[u.id].score == 4.0
    rewritten = store.update_unit(
        u.model_copy(update={"guidance": Lesson(text="Check the lockfile and the venv.")}),
        operation="refine",
    )
    assert store.unit_facets()[0].review is None
    assert store.latest_reviews({u.id: rewritten.content_hash()}) == {}


def test_trajectory_summaries_follow_writes_and_are_backfilled(
    tmp_path, repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    path = tmp_path / "lib.db"
    store = SQLiteGraphStore(path)
    store.put_trajectory(repair_trajectory)
    reading = failed_attempt.model_copy(update={"tags": ["document"], "project": "p1"})
    store.put_trajectory(reading)
    newest, oldest = store.trajectory_summaries()
    assert (newest.id, oldest.id) == (reading.id, repair_trajectory.id)
    assert (oldest.task, oldest.outcome, oldest.steps, oldest.tags) == (
        repair_trajectory.task,
        repair_trajectory.outcome,
        len(repair_trajectory.steps),
        list(repair_trajectory.tags),
    )
    assert datetime.fromisoformat(oldest.created_at) == repair_trajectory.created_at
    assert [t.id for t in store.trajectory_summaries(without_tags=["document"])] == [
        repair_trajectory.id
    ]
    assert [t.id for t in store.trajectory_summaries(projects=["p1"])] == [reading.id]
    assert [t.id for t in store.trajectory_summaries(projects=[None])] == [repair_trajectory.id]
    assert store.trajectory_summaries(outcome="no such outcome") == []
    # Rewritten (an upsert) and deleted: the index follows.
    store.put_trajectory(repair_trajectory.model_copy(update={"task": "Renamed"}))
    assert {t.task for t in store.trajectory_summaries()} == {"Renamed", reading.task}
    store._conn.execute("DELETE FROM trajectories WHERE id = ?", (reading.id,))
    assert [t.id for t in store.trajectory_summaries()] == [repair_trajectory.id]
    # A library from before the index: its rows are filled when it is opened.
    store._conn.execute("DELETE FROM trajectory_index")
    store.close()
    reopened = SQLiteGraphStore(path)
    assert [t.task for t in reopened.trajectory_summaries()] == ["Renamed"]
    reopened.close()


def test_trajectory_tags_without_loading_and_backfilled(
    tmp_path, repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    path = tmp_path / "lib.db"
    store = SQLiteGraphStore(path)
    reading = repair_trajectory.model_copy(update={"tags": ["document", "x"]})
    store.put_trajectory(reading)
    store.put_trajectory(failed_attempt)
    assert store.trajectory_tags([reading.id, "missing", reading.id]) == {
        reading.id: ["document", "x"]
    }
    # A file from before the column: dropped and re-opened, the tags are backfilled.
    store._conn.execute("ALTER TABLE trajectories DROP COLUMN tags")
    store.close()
    reopened = SQLiteGraphStore(path)
    assert reopened.trajectory_tags([reading.id, failed_attempt.id]) == {
        reading.id: ["document", "x"],
        failed_attempt.id: list(failed_attempt.tags),
    }
    reopened.close()


def test_revision_changes_on_own_and_other_writes(tmp_path, repair_trajectory: Trajectory):
    path = tmp_path / "lib.db"
    store, other = SQLiteGraphStore(path), SQLiteGraphStore(path)
    first = store.revision()
    assert store.revision() == first
    store.put_trajectory(repair_trajectory)
    second = store.revision()
    assert second != first
    other.set_meta("k", "v")
    assert store.revision() != second
    store.close()
    other.close()


def test_relations_by_type_and_direction(store: SQLiteGraphStore):
    r1 = Relation(type="fixed_by", src="a", dst="b", check="observed")
    r2 = Relation(type="requires", src="b", dst="c")
    store.add_relation(r1)
    store.add_relation(r2)
    assert store.relations("a") == [r1]
    assert store.relations("b", direction="in") == [r1]
    assert store.relations("b", direction="both", types=["requires"]) == [r2]
    store.remove_relation(r1.id)
    assert store.relations("a") == []


def test_lexical_search_matches_error_signatures(store: SQLiteGraphStore):
    u1, u2 = unit(), unit("Pin the flask version.")
    store.put_unit(u1)
    store.put_unit(u2)
    store.put_keys(
        u1.id, [IndexKey(kind="symptom", text="ModuleNotFoundError: No module named 'requests'")]
    )
    store.put_keys(u2.id, [IndexKey(kind="task", text="upgrade flask safely")])
    hits = store.search_lexical("ModuleNotFoundError: No module named 'numpy'", limit=5)
    assert hits[0][0] == u1.id
    assert all(uid != u2.id for uid, _ in hits)
    assert store.search_lexical("!!! ''", limit=5) == []


def test_put_keys_replaces_previous_keys(store: SQLiteGraphStore):
    u = unit()
    store.put_unit(u)
    store.put_keys(u.id, [IndexKey(kind="task", text="alpha beta")])
    store.put_keys(u.id, [IndexKey(kind="task", text="gamma")])
    assert store.search_lexical("alpha", limit=5) == []
    assert [k.text for k in store.keys(u.id)] == ["gamma"]


def test_vector_search_returns_nearest_unit(store: SQLiteGraphStore):
    u1, u2 = unit(), unit("b")
    store.put_unit(u1)
    store.put_unit(u2)
    store.put_keys(u1.id, [IndexKey(kind="task", text="x", vector=[1.0, 0.0, 0.0])])
    store.put_keys(u2.id, [IndexKey(kind="task", text="y", vector=[0.0, 1.0, 0.0])])
    hits = store.search_vectors([0.9, 0.1, 0.0], limit=1)
    assert hits[0][0] == u1.id and hits[0][1] > 0.9


def test_usage_events_are_stored_and_updated(store: SQLiteGraphStore):
    ev = UsageEvent(task="t", retrieved=["a", "b"], selected=["a"], supplied=["a"])
    store.put_usage(ev)
    store.put_usage(ev.model_copy(update={"applied": ["a"], "outcome": "success"}))
    assert store.get_usage(ev.id).applied == ["a"]
    assert [e.id for e in store.usage_for("a")] == [ev.id]
    assert [e.id for e in store.usage_for("b")] == [ev.id]
    assert store.usage_for("z") == []


def test_file_store_persists_across_reopen(tmp_path):
    path = tmp_path / "exp.db"
    s = SQLiteGraphStore(path)
    u = unit()
    s.put_unit(u)
    s.put_keys(u.id, [IndexKey(kind="task", text="persisted key", vector=[0.0, 1.0])])
    s.close()
    s2 = SQLiteGraphStore(path)
    assert s2.get_unit(u.id) == u
    assert s2.search_lexical("persisted", limit=1)[0][0] == u.id
    assert s2.search_vectors([0.0, 1.0], limit=1)[0][0] == u.id
    s2.close()


def test_transaction_rolls_back_on_error(store: SQLiteGraphStore):
    u = unit()
    try:
        with store.transaction():
            store.put_unit(u)
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    assert store.get_unit(u.id) is None
    assert store.history(u.id) == []


def test_lexical_search_ignores_stopwords(store: SQLiteGraphStore):
    u = unit()
    store.put_unit(u)
    store.put_keys(u.id, [IndexKey(kind="task", text="Install the declared package")])
    assert store.search_lexical("translate the poem into a language", limit=5) == []
    assert store.search_lexical("the package", limit=5)[0][0] == u.id


def test_nested_transaction_rolls_back_only_its_own_changes(store: SQLiteGraphStore):
    outer, inner = unit("outer"), unit("inner")
    with store.transaction():
        store.put_unit(outer)
        try:
            with store.transaction():
                store.put_unit(inner)
                raise RuntimeError("discard inner")
        except RuntimeError:
            pass
    assert store.get_unit(outer.id) is not None
    assert store.get_unit(inner.id) is None


def _random_vector(rng, dim: int = 8) -> list[float]:
    return rng.normal(size=dim).tolist()


def test_packed_vectors_survive_reopen_and_invalidate_only_on_key_changes(tmp_path, monkeypatch):
    import numpy as np

    from agentexp.store import vector_cache

    monkeypatch.setattr(vector_cache, "MIN_BYTES", 1)
    path = tmp_path / "packed.db"
    first = SQLiteGraphStore(path, cache_vectors=True)
    first.put_keys("a", [IndexKey(kind="goal", text="a", vector=[3, 4])])
    first.put_keys("b", [IndexKey(kind="task", text="b", vector=[1, 0])])
    first.put_keys("c", [IndexKey(kind="task", text="c", vector=[0, 0])])
    query = [0, 1]
    original = first.search_vectors(query)
    assert isinstance(first._vectors()._base, np.memmap)
    first.close()
    writes = []
    real_write = vector_cache._write

    def record_write(*args):
        writes.append(1)
        return real_write(*args)

    monkeypatch.setattr(vector_cache, "_write", record_write)
    store = SQLiteGraphStore(path, cache_vectors=True)
    peer = SQLiteGraphStore(path)
    assert store.search_vectors(query) == original == peer.search_vectors(query)
    peer.put_usage(UsageEvent(task="test"))
    assert store.search_vectors(query) == original
    assert not writes
    peer.put_keys("b", [IndexKey(kind="task", text="b", vector=[0, 1])])
    assert store.search_vectors(query)[0] == ("b", 1.0)
    assert writes == [1]
    # Local writes update a small in-memory tail without copying the mapped matrix.
    for n in range(40):
        store.put_keys(f"new{n}", [IndexKey(kind="tag", text="test", vector=[0, 1])])
    store.delete_keys("a")
    assert store.search_vectors(query, limit=50) == peer.search_vectors(query, limit=50)
    assert isinstance(store._vectors()._base, np.memmap)
    assert writes == [1]
    store._vectors()._compact()
    assert store.search_vectors(query, limit=50) == peer.search_vectors(query, limit=50)
    store.close()
    peer.close()


def test_packed_vectors_preserve_rollback_and_handle_damaged_files(tmp_path, monkeypatch):
    import pytest

    from agentexp.store import vector_cache

    monkeypatch.setattr(vector_cache, "MIN_BYTES", 1)
    path = tmp_path / "test.db"
    cache = tmp_path / "test.db.vectors"
    store = SQLiteGraphStore(path, cache_vectors=True)
    store.put_keys("a", [IndexKey(kind="goal", text="a", vector=[0, 1])])
    assert store.search_vectors([0, 1]) == [("a", 1)]
    with pytest.raises(RuntimeError), store.transaction():
        store.delete_keys("a")
        assert not store.search_vectors([0, 1])
        raise RuntimeError("rollback")
    assert store.search_vectors([0, 1]) == [("a", 1)]
    store.close()
    cache.write_bytes(b"unrelated file")
    reopened = SQLiteGraphStore(path, cache_vectors=True)
    assert reopened.search_vectors([0, 1]) == [("a", 1)]
    assert cache.read_bytes() == b"unrelated file"
    reopened.close()


def test_shared_cosine_scan_matches_separate_rankings(store, monkeypatch):
    import numpy as np

    rng = np.random.default_rng(143)
    for i in range(60):
        store.put_keys(str(i), [
            IndexKey(kind=kind, text=kind, vector=_random_vector(rng))
            for kind in ("goal", "task", "tag")
        ])
    weights = {"task": 0.4, "goal": 1.2, "tag": 0}
    query = _random_vector(rng)
    raw = store.search_vectors(query)
    weighted = store.search_vectors(query, kind_weights=weights)
    index = store._vectors()
    scans = []
    compute = index.similarities
    monkeypatch.setattr(index, "similarities", lambda q: scans.append(1) or compute(q))
    assert store.search_vectors_with_raw(query, limit=20, kind_weights=weights) == (raw, weighted)
    assert scans == [1]


def test_vector_index_follows_own_writes_without_reloading(tmp_path, monkeypatch):
    """Writes update the loaded vector index in place: replacing, deleting and purging keys
    give the same hits as a fresh load, and none of them reloads every vector."""
    import numpy as np

    import agentexp.store.sqlite as sqlite_mod

    rng = np.random.default_rng(0)
    path = tmp_path / "v.db"
    store = SQLiteGraphStore(path)
    units = [unit(f"lesson {i}") for i in range(40)]
    for u in units:
        store.put_unit(u)
        store.put_keys(
            u.id,
            [
                IndexKey(kind="guidance", text=u.guidance.text, vector=_random_vector(rng)),
                IndexKey(kind="task", text="t", vector=_random_vector(rng)),
                IndexKey(kind="tag", text="no vector"),
            ],
        )
    query = _random_vector(rng)
    store.search_vectors(query)  # load the index

    loads = []
    real_index = sqlite_mod._VectorIndex
    monkeypatch.setattr(
        sqlite_mod, "_VectorIndex", lambda rows: loads.append(len(rows)) or real_index(rows)
    )
    for i, u in enumerate(units):
        if i % 3 == 0:
            store.put_keys(u.id, [IndexKey(kind="guidance", text="x", vector=_random_vector(rng))])
        elif i % 3 == 1:
            store.delete_keys(u.id)
        store.search_vectors(query)
    store.purge_unit(units[2].id, "test")
    hits = store.search_vectors(query, limit=50, kind_weights={"task": 0.5})
    assert loads == []
    assert units[1].id not in dict(hits) and units[2].id not in dict(hits)

    fresh = SQLiteGraphStore(path)
    expected = fresh.search_vectors(query, limit=50, kind_weights={"task": 0.5})
    assert [u for u, _ in hits] == [u for u, _ in expected]
    assert np.allclose([s for _, s in hits], [s for _, s in expected])
    store.close()
    fresh.close()


def test_vector_index_compacts_and_survives_rollback(store: SQLiteGraphStore):
    import numpy as np

    rng = np.random.default_rng(1)
    u, v = unit("a"), unit("b")
    store.put_unit(u)
    store.put_unit(v)
    store.put_keys(v.id, [IndexKey(kind="guidance", text="b", vector=[0.0, 1.0])])
    store.search_vectors([1.0, 0.0])
    for _ in range(3000):  # enough dead rows to compact several times
        store.put_keys(u.id, [IndexKey(kind="guidance", text="a", vector=_random_vector(rng, 2))])
    store.put_keys(u.id, [IndexKey(kind="guidance", text="a", vector=[1.0, 0.0])])
    assert store.search_vectors([1.0, 0.0], limit=5) == [(u.id, 1.0), (v.id, 0.0)]

    try:
        with store.transaction():
            store.delete_keys(u.id)
            assert [h for h, _ in store.search_vectors([1.0, 0.0])] == [v.id]
            raise RuntimeError
    except RuntimeError:
        pass
    assert [h for h, _ in store.search_vectors([1.0, 0.0])] == [u.id, v.id]


def test_vector_index_switches_to_a_new_embedding_dimension(store: SQLiteGraphStore):
    u, v = unit("a"), unit("b")
    store.put_unit(u)
    store.put_unit(v)
    store.put_keys(u.id, [IndexKey(kind="guidance", text="a", vector=[1.0, 0.0])])
    assert store.search_vectors([1.0, 0.0])[0][0] == u.id
    store.put_keys(v.id, [IndexKey(kind="guidance", text="b", vector=[0.0, 0.0, 1.0])])
    # Like a fresh load of a mixed library: the most recent dimension is the one searched.
    assert store.search_vectors([1.0, 0.0]) == []
    assert [h for h, _ in store.search_vectors([0.0, 0.0, 1.0])] == [v.id]
