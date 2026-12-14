"""Regression tests for Phase 2: KeyKind field-weighted retrieval and automatic graph linking."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from helpers import EMBEDDER, admit

from agentexp import Context, ExperienceLibrary, Step, Trajectory
from agentexp.llm.base import ScriptedLLM
from agentexp.maintenance import Maintainer
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    UsageEvent,
)
from agentexp.organization import compact_task_key, index_keys, link_judged
from agentexp.store import IndexKey, SQLiteGraphStore
from agentexp.store.sqlite import SCHEMA_VERSION
from agentexp.utilization import Query, Retriever, Selector


def test_kind_weights_boost_symptom_over_short_task_keys_and_migrate_v5(tmp_path: Path):
    db_path = tmp_path / "v5.db"
    store = SQLiteGraphStore(db_path)
    u_task = ExperienceUnit(guidance=Lesson(text="general note"), conditions=Conditions(when="w"))
    u_sym = ExperienceUnit(
        guidance=Lesson(text="install missing wheel from vendor cache"),
        conditions=Conditions(when="offline build import error"),
    )
    store.put_unit(u_task)
    store.put_unit(u_sym)
    # Identical token in a short task key vs a longer symptom key; raw BM25 favors the shorter row.
    store.put_keys(
        u_task.id,
        [IndexKey(kind="task", text="ImportError wheel", vector=[0.8, 0.2])],
    )
    store.put_keys(
        u_sym.id,
        [
            IndexKey(
                kind="symptom",
                text="ImportError wheel missing during isolated build step",
                vector=[0.8, 0.2],
            )
        ],
    )
    weights = {"symptom": 2.0, "task": 0.3}
    lex_hits = store.search_lexical("ImportError wheel", limit=5, kind_weights=weights)
    vec_hits = store.search_vectors([0.8, 0.2], limit=5, kind_weights=weights)
    assert lex_hits[0][0] == u_sym.id
    assert vec_hits[0][0] == u_sym.id
    # Zero weight excludes a key kind completely.
    only_symptom = store.search_lexical("ImportError wheel", limit=5, kind_weights={"task": 0.0})
    assert [uid for uid, _ in only_symptom] == [u_sym.id]
    store.close()

    # Simulate a schema-5 database (2-column keys_fts without ``kind``) and verify migration to v6.
    conn = sqlite3.connect(db_path)
    conn.execute("DROP TABLE keys_fts")
    conn.execute("CREATE VIRTUAL TABLE keys_fts USING fts5 (text, unit_id UNINDEXED)")
    conn.execute("UPDATE meta SET value = '5' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    migrated = SQLiteGraphStore(db_path)
    try:
        assert migrated.get_meta("schema_version") == SCHEMA_VERSION
        after = migrated.search_lexical("ImportError wheel", limit=5, kind_weights=weights)
        assert after[0][0] == u_sym.id
    finally:
        migrated.close()


def test_compact_task_key_strips_code_fences_and_long_boilerplate(store: SQLiteGraphStore):
    short = "Make the failing test suite of the shop-api project pass"
    assert compact_task_key(short) == short

    bloated = (
        "Fix the authentication regression in gateway middleware when tokens refresh.\n\n"
        "```python\n"
        "def broken_stacktrace():\n"
        "    raise RuntimeError('noise token pineapple banana')\n"
        "```\n\n"
        + ("Extra issue template boilerplate paragraph. " * 20)
    )
    compacted = compact_task_key(bloated)
    assert len(compacted) <= 240
    assert "pineapple" not in compacted
    assert compacted.startswith("Fix the authentication regression")

    traj = Trajectory(
        task=bloated,
        steps=[Step(action="pytest", error="KeyError: 'refresh_token'")],
        outcome="failure",
    )
    store.put_trajectory(traj)
    unit = ExperienceUnit(
        guidance=Lesson(text="Preserve refresh_token in session payload."),
        conditions=Conditions(when="token refresh fails"),
        evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0))],
    )
    keys = {k.kind: k.text for k in index_keys(store, None, unit)}
    assert "pineapple" not in keys["task"]
    assert keys["symptom"] == "KeyError: 'refresh_token'"


def test_retriever_field_routing_prioritizes_symptom_match_over_task_noise(
    store: SQLiteGraphStore,
):
    t_noisy = Trajectory(
        task="Debug ValueError invalid literal in billing checkout",
        steps=[Step(action="ls", observation="ok")],
        outcome="success",
    )
    t_real = Trajectory(
        task="Run nightly reconciliation job",
        steps=[
            Step(
                action="python reconcile.py",
                error="ValueError: invalid literal for Decimal",
            )
        ],
        outcome="success",
    )
    store.put_trajectory(t_noisy)
    store.put_trajectory(t_real)

    noisy_unit = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Check CSS alignment on checkout button."),
            conditions=Conditions(when="button layout looks off"),
            evidence=[EvidenceRef(trajectory_id=t_noisy.id, step_span=(0, 0))],
        ),
    )
    symptom_unit = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Strip currency symbols before constructing Decimal."),
            conditions=Conditions(when="parsing monetary amounts"),
            evidence=[EvidenceRef(trajectory_id=t_real.id, step_span=(0, 0))],
        ),
    )
    query = Query(
        task="Process invoice totals",
        symptoms=["ValueError: invalid literal for Decimal"],
    )
    pool = Retriever(store, None).retrieve(query)
    ids = [c.unit.id for c in pool]
    assert ids[0] == symptom_unit.id
    assert ids.index(symptom_unit.id) < ids.index(noisy_unit.id)


def test_link_variants_connects_complementary_branches_for_automatic_region_discovery():
    lib = ExperienceLibrary.open(":memory:")
    traj = lib.add_trajectory(
        Trajectory(
            task="Fix missing module in tests",
            steps=[
                Step(action="pytest", error="ModuleNotFoundError: No module named 'yaml'"),
                Step(action="pip install -e .", observation="ok"),
                Step(action="pytest", observation="passed"),
            ],
            outcome="success",
            task_family="python-deps",
        )
    )
    branches = [
        (
            "Use uv sync when uv.lock is present.",
            Condition(kind="environment", statement="uv.lock exists", key="fact:uv_lock"),
        ),
        (
            "Use pip install -r requirements.txt in standard virtualenvs.",
            Condition(kind="tool", statement="pip available", key="tool:pip"),
        ),
        (
            "Use conda install --file environment.yml inside conda environments.",
            Condition(kind="environment", statement="conda env active", key="fact:conda"),
        ),
    ]
    created = []
    for text, cond in branches:
        u = ExperienceUnit(
            guidance=Lesson(text=text),
            conditions=Conditions(
                when="Python tests fail at import time with ModuleNotFoundError",
                items=[cond],
            ),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 2))],
            task_family="python-deps",
        )
        lib.store.put_unit(u, operation="propose")
        created.append(u)

    # First pass admits all three and automatically wires ``variant_of`` edges.
    admit_plan = lib.maintain(created, sweep=False)
    assert [d.operation for d in admit_plan.decisions] == ["admit", "admit", "admit"]
    variant_edges = [
        r
        for u in created
        for r in lib.store.relations(u.id, types=["variant_of"], direction="both")
    ]
    assert variant_edges

    # Second pass (sweep) discovers the 3-unit region automatically without manual relations.
    sweep_plan = lib.maintain(
        [],
        sweep=True,
    )
    flagged = {d.unit_id for d in sweep_plan.decisions if d.operation == "flag"}
    assert flagged == {u.id for u in created}


def test_hybrid_link_judged_supports_vector_neighbors_and_required_by():
    class OrthogonalEmbedder:
        name = "ortho"

        def embed(self, texts):
            out = []
            for t in texts:
                # Map two lexically disjoint phrases to the same vector direction.
                if "migration" in t.lower() or "alembic" in t.lower():
                    out.append([1.0, 0.0])
                else:
                    out.append([0.0, 1.0])
            return out

    emb = OrthogonalEmbedder()
    store = SQLiteGraphStore(":memory:")
    try:
        deploy = ExperienceUnit(
            guidance=Lesson(text="Roll out application containers to production."),
            conditions=Conditions(when="shipping a release with schema migrations"),
            status="admitted",
        )
        prereq = ExperienceUnit(
            guidance=Lesson(text="Run alembic upgrade head and verify revision."),
            conditions=Conditions(when="applying alembic revisions"),
            status="admitted",
        )
        store.put_unit(deploy)
        store.put_unit(prereq)
        from agentexp.organization import index_unit

        index_unit(store, emb, deploy)
        index_unit(store, emb, prereq)

        # Lexical search on prereq finds nothing in deploy (disjoint vocabulary),
        # but hybrid vector search surfaces deploy as N1, and required_by reverses direction.
        assert store.search_lexical("applying alembic revisions") == [
            (prereq.id, store.search_lexical("applying alembic revisions")[0][1])
        ]
        llm = ScriptedLLM(
            [
                json.dumps(
                    {
                        "relations": [
                            {
                                "ref": "[N1]",  # models echo the prompt's bracketed label
                                "type": "required_by",
                                "why": "deploy needs schema upgraded first",
                            }
                        ]
                    }
                )
            ]
        )
        rels = link_judged(store, llm, prereq, embedder=emb)
        assert len(rels) == 1
        assert (rels[0].type, rels[0].src, rels[0].dst) == ("requires", deploy.id, prereq.id)
    finally:
        store.close()


def test_region_consolidation_records_supersedes_and_selector_deduplicates_it(
    store: SQLiteGraphStore, repair_trajectory: Trajectory
):
    store.put_trajectory(repair_trajectory)
    u1 = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Carefully install missing pip packages before rerunning."),
            conditions=Conditions(when="ModuleNotFoundError in pytest"),
            evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2))],
            task_family="deps",
        ),
    )
    u2 = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Carefully check uv.lock before installing missing packages."),
            conditions=Conditions(when="ModuleNotFoundError in pytest"),
            evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2))],
            task_family="deps",
        ),
    )
    store.put_usage(
        UsageEvent(
            task="ModuleNotFoundError in pytest",
            supplied=[u1.id],
            applied=[u1.id],
            outcome="success",
        )
    )
    reply = json.dumps(
        {
            "units": [
                {
                    "text": "Check uv.lock or requirements and install missing packages.",
                    "when": "ModuleNotFoundError in pytest",
                    "conditions": [],
                }
            ],
            "conditions": [],
            "sources": {u1.id: [0], u2.id: [0]},
        }
    )
    plan = Maintainer(store, EMBEDDER, llm=ScriptedLLM([reply])).consolidate_region([u1.id, u2.id])
    assert [d.operation for d in plan.decisions] == ["consolidate_region"]
    [new_unit] = store.list_units(status="admitted")
    superseded = {r.dst for r in store.relations(new_unit.id, types=["supersedes"])}
    assert superseded == {u1.id, u2.id}

    # Even if an old unit were force-rolled-back to admitted alongside new_unit, Selector
    # treats ``supersedes`` as covering it and supplies only one.
    Maintainer(store, EMBEDDER).rollback(u1.id, 1)
    pool = Retriever(store, EMBEDDER).retrieve(Query(task="ModuleNotFoundError in pytest"))
    sel = Selector(store).select(pool, Context())
    chosen_ids = {s.unit.id for s in sel.items}
    assert not ({new_unit.id, u1.id} <= chosen_ids)
