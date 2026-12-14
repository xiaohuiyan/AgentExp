import json

import pytest
from typer.testing import CliRunner

from agentexp import Condition, Conditions, ExperienceLibrary, ExperienceUnit, Lesson, Review, cli
from agentexp.formation.document import scope_condition
from agentexp.llm.base import ScriptedLLM
from agentexp.organization.keys import condition_key_text, index_unit
from agentexp.store import IndexKey
from agentexp.utilization.context import Context, Query
from agentexp.utilization.retrieval import Retriever
from agentexp.utilization.selection import ApplicabilityChecker


class SimpleVectors:
    name = "test-vectors"

    def embed(self, texts):
        return [[1.0, 0.0] if "photo" in t else [0.0, 1.0] for t in texts]


def create_unit(uid="a", when="export photos"):
    return ExperienceUnit(
        id=uid,
        status="admitted",
        goal="file format",
        guidance=Lesson(text="Compare output quality."),
        conditions=Conditions(
            when=when,
            items=[
                scope_condition("dataset abc", "en"),
                scope_condition("数据集甲", "zh"),
                Condition(kind="task", statement="night scenes", essential=False),
                Condition(kind="tool", statement="converter", key="tool:convert"),
                Condition(
                    kind="environment", statement="offline", excludes=True, key="fact:offline"
                ),
            ],
        ),
    )


def answer(n=1):
    return json.dumps(
        {
            "items": [
                dict(ref=j + 1, subject="photos", operation="export", qualifiers=["night scenes"])
                for j in range(n)
            ]
        }
    )


def test_structured_facets_keep_guards_out_of_profile_and_reviews_current(tmp_path):
    u = create_unit()
    facets = u.conditions.facets()
    assert facets.task == ["export photos", "night scenes"]
    assert [c.statement for c in facets.runtime] == ["converter"]
    assert [c.statement for c in facets.exclusions] == ["offline"]
    assert len(facets.evidence) == 2
    assert condition_key_text(u.conditions) == "export photos; night scenes; converter"
    llm = ScriptedLLM([answer(), answer()])
    path = tmp_path / "lib.db"
    with ExperienceLibrary.open(path, embedder=SimpleVectors(), llm=llm) as lib:
        store = lib.store
        store.put_unit(u)
        index_unit(store, lib.embedder, u)
        store.put_review(
            Review(unit_id=u.id, unit_version=u.version, content_hash=u.content_hash(), score=4)
        )
        before = [k for k in store.keys(u.id) if k.kind != "condition"]
        preview = lib.structure_conditions(extract=True)
        assert preview.condition_texts == {"a": "photos; export; night scenes"}
        assert json.loads(llm.calls[0].prompt) == [{"ref": 1, "task": facets.task}]
        assert lib.get("a") == u
        assert lib.structure_conditions(extract=True, dry_run=False).updated_units == 1
        assert lib.structure_conditions(extract=True, dry_run=False).updated_units == 0
        assert [k for k in store.keys(u.id) if k.kind != "condition"] == before
        assert lib.review_of("a").score == 4
    with ExperienceLibrary.open(path, embedder=SimpleVectors()) as lib:
        revised = lib.get("a")
        assert revised.content_hash() == u.content_hash()
        assert revised.conditions.current_profile().subject == "photos"
        assert revised.conditions.items == u.conditions.items
        checks = ApplicabilityChecker().check(revised, Context(tools=[], facts={"offline": True}))
        assert [c.status for c in checks[-2:]] == ["contradicted", "contradicted"]
        lib.reindex()
        [ck] = [k for k in lib.store.keys("a") if k.kind == "condition"]
        assert ck.text == preview.condition_texts["a"] and ck.vector == [1.0, 0.0]
        stale = revised.conditions.model_copy(update={"when": "export charts"})
        assert stale.current_profile() is None
        assert "photos" not in condition_key_text(stale)
        lib.structure_conditions(overwrite=True, dry_run=False)
        assert lib.get("a").conditions.task_profile is None
        assert lib.structure_conditions().considered == 0


def test_legacy_condition_refresh_cli_is_scoped_and_idempotent(tmp_path):
    db = str(tmp_path / "legacy.db")
    with ExperienceLibrary.open(db) as lib:
        for uid in ["a", "b"]:
            u = create_unit(uid)
            lib.store.put_unit(u)
            lib.store.put_keys(
                uid,
                [
                    IndexKey(kind="condition", text="dataset abc"),
                    IndexKey(kind="goal", text=u.goal),
                ],
            )
    runner = CliRunner()
    args = ["structure-conditions", "--db", db, "--unit-id", "a", "--embedder", "bm25"]
    preview = runner.invoke(cli.app, args)
    assert preview.exit_code == 0, preview.exception
    assert json.loads(preview.stdout)["updated_units"] == 0
    applied = runner.invoke(cli.app, [*args, "--apply"])
    assert applied.exit_code == 0, applied.exception
    assert json.loads(applied.stdout)["updated_units"] == 1
    with ExperienceLibrary.open(db) as lib:
        assert lib.structure_conditions(unit_ids=["a"]).considered == 0
        assert lib.store.keys("b")[0].text == "dataset abc"
        assert [i for i, _ in lib.store.search_lexical("dataset")] == ["b"]
        assert lib.get("a").version == 1


def test_failure_to_extract_does_not_partially_write(tmp_path):
    with ExperienceLibrary.open(tmp_path / "bad.db", llm=ScriptedLLM([answer(), answer()])) as lib:
        for uid in ["a", "b"]:
            lib.store.put_unit(create_unit(uid))
        with pytest.raises(ValueError, match="incomplete"):
            lib.structure_conditions(extract=True, dry_run=False)
        assert all(lib.get(uid).version == 1 for uid in ["a", "b"])


def test_member_fit_reranks_shared_goal_without_extra_queries(store):
    for uid, context in [("a", "charts"), ("b", "night photos")]:
        u = create_unit(uid, context)
        store.put_unit(u)
        shared = IndexKey(kind="goal", text="file format")
        store.put_keys(uid, [shared, IndexKey(kind="condition", text=context)])
        store.bind_decision_point(uid, shared)

    # Both candidates match the node first. Only one has the applicable setting.
    class Tied:
        def __getattr__(self, k):
            return getattr(store, k)

        def search_lexical(self, *args, **kwargs):
            return [("a", 1.0), ("b", 1.0)]

    query = Query(task="file format for night photos")
    old = Retriever(Tied(), None, pool_size=1, condition_weight=0)
    new = Retriever(Tied(), None, pool_size=1)
    assert old.retrieve(query)[0].unit.id == "a"
    [first] = new.retrieve(query)
    assert first.unit.id == "b" and first.condition_fit > 0
    assert Retriever(Tied(), None, pool_size=1, search_budget=1).retrieve(query)[0].unit.id == "a"
    assert Retriever(Tied(), None, exclude=["b"]).retrieve(query)[0].unit.id == "a"
