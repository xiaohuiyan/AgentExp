import json

import numpy as np
import pytest
from typer.testing import CliRunner

from agentexp import Conditions, ExperienceLibrary, ExperienceUnit, IntentProfile, Lesson, cli
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Condition
from agentexp.store import IndexKey
from agentexp.utilization.context import Query
from agentexp.utilization.reranking import DecisionReranker
from agentexp.utilization.retrieval import Retriever


class Encoder:
    name = "intent-tests"

    def embed(self, texts):
        return [[1.0, 0.0] if "chart" in t else [0.0, 1.0] for t in texts]


def facts(n):
    return json.dumps(
        {
            "items": [
                dict(
                    ref=i + 1,
                    subject="chart",
                    operation="export",
                    decision_variable="file format",
                    qualifiers=["printing"],
                )
                for i in range(n)
            ]
        }
    )


def add(lib, uid, *, project=None, when="print"):
    u = ExperienceUnit(
        id=uid,
        title="chart export",
        goal="export " + uid,
        guidance=Lesson(text="print"),
        status="admitted",
        project=project,
        conditions=Conditions(
            when=when,
            items=[
                Condition(kind="task", statement="do not send", excludes=True),
            ],
        ),
    )
    lib.store.put_unit(u)
    lib.store.put_keys(
        uid,
        [
            IndexKey(kind="goal", text=u.goal, vector=[0, 1]),
            IndexKey(kind="guidance", text="print", vector=[0, 1]),
            IndexKey(kind="condition", text="print", vector=[0, 1]),
        ],
    )
    return u


def direct(lib):
    return lib.store.search_independent("chart", [1, 0], expand_nodes=False, lexical=False)


def test_independent_organization_does_not_rewrite_member(tmp_path):
    llm = ScriptedLLM([facts(2), json.dumps({"items": [{"ref": 1, "shared_goal": "chart type"}]})])
    with ExperienceLibrary.open(
        tmp_path / "units.db", embedder=Encoder(), llm=llm, retriever_options={"independent": True}
    ) as lib:
        units = [add(lib, uid) for uid in "ab"]
        report = lib.normalize_goals(independent=True, dry_run=False)
        assert (report.prepared_intents, report.linked_units, report.updated_units) == (2, 2, 0)
        assert [lib.get(i) for i in "ab"] == units
        point = lib.decision_point_for("a")
        assert point.goal == "chart type" and lib.decision_members(point.id) == ["a", "b"]
        assert lib.prepare_intents(dry_run=False).indexed == 0
        before = direct(lib)
        assert len(before) == 2 and before[0][1] == pytest.approx(0.45)
        initial = lib.store._member_cache.matrix.copy()
        changed = lib.rename_decision_point(point.id, "format", description="printing")
        assert changed.id == point.id and changed.version == 2
        assert lib.store.keys(changed.id)[0].text == "format printing"
        assert direct(lib) == before
        split = lib.assign_decision_point("b", "chart type")
        assert split.id != changed.id
        assert direct(lib) == before
        assert (
            lib.store.search_independent("chart", [1, 0], node_weight=0.2, lexical=False)[0][0]
            == "b"
        )
        with pytest.raises(ValueError):
            lib.rename_decision_point(split.id, "format")
        lib.assign_decision_point("b", "format")
        assert lib.decision_members(changed.id) == ["a", "b"]
        assert direct(lib) == before
        np.testing.assert_array_equal(lib.store._member_cache.matrix, initial)
        assert not lib.store.get_decision_point(split.id)
        assert [lib.get(i) for i in "ab"] == units
        assert len(lib.search("chart")) == 2
        lib.reindex()
        assert direct(lib) == before and lib.store.keys(changed.id)[0].text == "format printing"
        assert lib.store._conn.execute(
            "select count(*) from keys where kind='goal'"
        ).fetchone() == (1,)
        assert lib.store.get_intent("a").text() == "chart export file format printing"


def test_fingerprint_preview_rollback_and_purge(tmp_path):
    llm = ScriptedLLM([facts(1), facts(1)])
    with ExperienceLibrary.open(tmp_path / "test.db", embedder=Encoder(), llm=llm) as lib:
        u = add(lib, "a")
        preview = lib.prepare_intents()
        assert not lib.store.get_intent("a")
        assert "do not send" not in str(llm.calls)
        lib.prepare_intents(dry_run=False)
        assert direct(lib)
        assert lib.store.search_independent("chart", None)
        with pytest.raises(RuntimeError), lib.store.transaction():
            lib.store.delete_keys("a")
            assert not direct(lib)
            raise RuntimeError()
        assert direct(lib)
        lib.store.update_unit(u.model_copy(update={"title": "changed"}), operation="edit")
        assert not direct(lib)
        assert not lib.store.search_independent("chart", None)
        with pytest.raises(ValueError, match="stale"):
            lib.store.put_intent("a", preview.profiles["a"], [1, 0])
        current = lib.get("a")
        profile = preview.profiles["a"].model_copy(
            update={"source_hash": IntentProfile.fingerprint(current)}
        )
        lib.store.put_intent("a", profile, [1, 0])
        lib.assign_decision_point("a", "format")
        lib.store.purge_unit("a", "erase")
        assert not lib.store.get_intent("a") and not direct(lib)
        assert not lib.store.search_independent("chart", None)


def test_scope_and_readers(tmp_path):
    db = tmp_path / "test.db"
    with ExperienceLibrary.open(db, embedder=Encoder(), llm=ScriptedLLM([facts(2)])) as lib:
        add(lib, "a")
        add(lib, "b", project="other")
        lib.prepare_intents(dry_run=False)
        assert (
            lib.assign_decision_point("a", "format").id
            != lib.assign_decision_point("b", "format").id
        )
        with ExperienceLibrary.open(db, embedder=Encoder()) as reader:
            assert len(direct(reader)) == 2
            lib.store.delete_keys("a")
            assert [i for i, _, _ in direct(reader)] == ["b"]
        with pytest.raises(ValueError, match="node_weight"):
            lib.store.search_independent("", [1, 0], node_weight=2)


def test_preparation_cli_and_text_only(tmp_path, monkeypatch):
    db = tmp_path / "cli.db"
    with ExperienceLibrary.open(db, embedder=Encoder()) as lib:
        add(lib, "a")
    monkeypatch.setattr(cli, "_resolved", lambda db, spec: Encoder())
    monkeypatch.setattr(cli, "_llm", lambda spec: ScriptedLLM([facts(1)]))
    r = CliRunner().invoke(
        cli.app, ["prepare-intents", "--llm", "test", "--db", str(db), "--apply"]
    )
    assert r.exit_code == 0, r.output
    assert json.loads(r.stdout)["indexed"] == 1
    result = CliRunner().invoke(cli.app, ["search", "chart", "--db", str(db), "--independent"])
    assert result.exit_code == 0 and "chart export" in result.stdout


def test_invalid_extraction_is_atomic(tmp_path):
    empty = json.dumps({"items": []})
    with ExperienceLibrary.open(
        tmp_path / "invalid.db", embedder=Encoder(), llm=ScriptedLLM([empty, empty])
    ) as lib:
        add(lib, "a")
        with pytest.raises(ValueError, match="incomplete"):
            lib.prepare_intents(dry_run=False)
        assert not lib.store.get_intent("a")


def test_v2_replaces_legacy_without_changing_old_vector_text(tmp_path):
    answer = json.dumps(
        {
            "items": [
                {
                    "ref": 1,
                    "subject": "网页图片压缩",
                    "operation": "选择",
                    "decision_variable": "编码格式",
                }
            ]
        }
    )
    llm = ScriptedLLM([answer])
    with ExperienceLibrary.open(tmp_path / "v.db", embedder=Encoder(), llm=llm) as lib:
        u = add(lib, "a")
        old = IntentProfile(
            subject="网页图片压缩",
            operation="选择",
            decision_variable="编码格式",
            qualifiers=["推荐方案"],
            source_hash=IntentProfile.fingerprint(u),
        )
        legacy = old.model_dump_json(exclude={"version"})
        assert (
            IntentProfile.model_validate_json(legacy).text()
            == "网页图片压缩 选择 编码格式 推荐方案"
        )
        lib.store.put_intent(u.id, old, [0, 1])
        lib.assign_decision_point(u.id, "shared-label")
        assert lib.prepare_intents(dry_run=False).indexed == 1
        current = lib.store.get_intent(u.id)
        assert current.version == 2 and current.text() == "网页图片压缩，如何选择编码格式？"
        assert "shared-label" not in llm.calls[0].prompt
        assert lib.prepare_intents(dry_run=False).indexed == 0
        lib.reindex()
        assert lib.store.get_intent(u.id) == current


def test_listwise_reorders_before_pool_cut_and_preserves_relevance(tmp_path):
    with ExperienceLibrary.open(
        tmp_path / "rerank.db", embedder=Encoder(), llm=ScriptedLLM([facts(3)])
    ) as lib:
        for uid in "abc":
            add(lib, uid)
        lib.prepare_intents(dry_run=False)
        for uid in "abc":
            lib.assign_decision_point(uid, "shared-label")
        model = ScriptedLLM(['{"order":[3,2,1]}'])
        ret = Retriever(
            lib.store,
            Encoder(),
            independent=True,
            pool_size=2,
            reranker=DecisionReranker(model, weight=1),
        )
        result = ret.retrieve(Query(task="chart"))
        assert [c.unit.id for c in result] == ["c", "b"]
        assert result[0].score > result[1].score
        assert all(c.score == c.raw_score == c._retriever_score for c in result)
        assert result[0].relevance == result[1].relevance
        assert "shared-label" not in model.calls[0].prompt
        assert len(json.loads(model.calls[0].prompt)["candidates"]) == 3
        assert len(model.calls) == 1
        with pytest.raises(ValueError, match="requires independent"):
            Retriever(lib.store, Encoder(), reranker=DecisionReranker(model))
        with pytest.raises(ValueError, match="weight"):
            DecisionReranker(model, weight=2)


@pytest.mark.parametrize(
    "response",
    [
        [],
        ["{}"],
        ['{"order":[2,2]}'],
        ['{"order":[1]}'],
        ['{"order":[2,0]}'],
        ['{"order":[true,2]}'],
    ],
)
def test_rerank_falls_back_atomically(tmp_path, response):
    with ExperienceLibrary.open(
        tmp_path / "bad.db", embedder=Encoder(), llm=ScriptedLLM([facts(2)])
    ) as lib:
        for uid in "ab":
            add(lib, uid)
        lib.prepare_intents(dry_run=False)
        model = ScriptedLLM(response)
        ret = Retriever(lib.store, Encoder(), independent=True, reranker=DecisionReranker(model))
        query = Query(task="chart")
        assert ret.retrieve(query) == Retriever(lib.store, Encoder(), independent=True).retrieve(
            query
        )
        assert len(model.calls) == 1


def test_cli_rerank_explicit_opt_in(tmp_path, monkeypatch):
    db = tmp_path / "reranked.db"
    with ExperienceLibrary.open(db, embedder=Encoder(), llm=ScriptedLLM([facts(2)])) as lib:
        for uid in "ab":
            add(lib, uid)
        lib.prepare_intents(dry_run=False)
    model = ScriptedLLM(['{"order":[2,1]}'])
    monkeypatch.setattr(cli, "_resolved", lambda db, spec: Encoder())
    monkeypatch.setattr(cli, "_llm", lambda spec: model if spec else None)
    args = ["search", "chart", "--db", str(db), "--rerank-weight", "1", "--llm", "test"]
    assert CliRunner().invoke(cli.app, args).exit_code != 0
    assert not model.calls
    r = CliRunner().invoke(cli.app, [*args, "--independent"])
    assert r.exit_code == 0, r.output
    assert r.stdout.strip().split()[0] == "b"
    assert len(model.calls) == 1
    compact = ScriptedLLM(['{"order":[2]}'])
    monkeypatch.setattr(cli, "_llm", lambda spec: compact if spec else None)
    r = CliRunner().invoke(cli.app, [*args, "--independent", "--guided-recall"])
    assert r.exit_code == 0 and r.stdout.strip().split()[0] == "b"
    assert isinstance(json.loads(compact.calls[0].prompt)["candidates"][0], list)


def test_guidance_rescues_tail_without_displacing_head(tmp_path):
    with ExperienceLibrary.open(tmp_path / "wide.db", embedder=Encoder()) as lib:
        st = lib.store
        for i in range(62):
            uid = f"u{i:02}"
            u = add(lib, uid)
            if i == 61:
                st.put_keys(
                    uid,
                    [
                        IndexKey(kind="guidance", text="chart", vector=[1, 0]),
                        IndexKey(kind="condition", text="print", vector=[0, 1]),
                    ],
                )
            pr = IntentProfile(
                subject="data",
                operation="export",
                decision_variable="format",
                source_hash=IntentProfile.fingerprint(u),
            )
            st.put_intent(uid, pr, [0, 1] if i == 61 else [1, 0])
        regular = st.search_independent("chart", [1, 0], limit=48)
        assert st._member_cache._guidance is None
        wide = st.search_independent("chart", [1, 0], limit=48, guided_recall=True)
        assert regular[:30] == wide[:30]
        assert "u61" not in [i for i, _, _ in regular]
        assert wide[30][0] == "u61" and len({i for i, _, _ in wide}) == 48
        model = ScriptedLLM(['{"order":[48]}', '{"order":[12]}'])
        rr = DecisionReranker(model, weight=1, compact=True)
        ret = Retriever(st, Encoder(), independent=True, guided_recall=True, reranker=rr)
        out = ret.retrieve(Query(task="chart"))
        assert len(out) == 20 and out[0].unit.id == "u61"
        assert out[0].relevance == pytest.approx(1.0)
        assert len(json.loads(model.calls[0].prompt)["candidates"]) == 48
        limited = Retriever(
            st, Encoder(), independent=True, guided_recall=True, reranker=rr, search_budget=12
        )
        assert len(limited.retrieve(Query(task="chart"))) == 12
        assert len(json.loads(model.calls[1].prompt)["candidates"]) == 12
        st.delete_keys("u61")
        assert "u61" not in [
            i for i, _, _ in st.search_independent("chart", [1, 0], limit=48, guided_recall=True)
        ]


def test_compact_prefix_preserves_unselected_order_and_rejects_bad_refs(tmp_path):
    with ExperienceLibrary.open(tmp_path / "compact.db", embedder=Encoder()) as lib:
        units = [add(lib, uid) for uid in "cab"]
        model = ScriptedLLM(['{"order":[2]}', '{"order":[2,2]}', '{"order":[4]}', "{}"])
        rr = DecisionReranker(model, compact=True)
        assert rr.order("chart", units) == ["b", "c", "a"]
        for _ in range(4):
            assert rr.order("chart", units) is None
        with pytest.raises(ValueError, match="independent"):
            Retriever(lib.store, Encoder(), guided_recall=True)
        with pytest.raises(ValueError, match="compact"):
            Retriever(
                lib.store,
                Encoder(),
                independent=True,
                guided_recall=True,
                reranker=DecisionReranker(model),
            )


def test_review_rescues_initial_match_without_exposing_ids(tmp_path):
    with ExperienceLibrary.open(tmp_path / "review.db", embedder=Encoder()) as lib:
        units = [add(lib, f"u{i:02}") for i in range(48)]
        first = [u.id for u in units[10:28] + units[:10] + units[28:]]
        model = ScriptedLLM([json.dumps({"order": list(range(1, 13))})])
        rr = DecisionReranker(model, compact=True, review_weight=0.15)
        chosen = rr.review("chart", units, first)
        data = json.loads(model.calls[0].prompt)
        assert len(data["candidates"]) == 28
        assert chosen[:2] == ["u31", "u30"]
        assert "u30" not in model.calls[0].prompt
        assert all(len(r) == 4 and r[-1] == "print" for r in data["candidates"])
        with pytest.raises(ValueError, match="compact"):
            DecisionReranker(model, review_weight=0.15)


def test_review_weight_and_fallback(tmp_path):
    with ExperienceLibrary.open(
        tmp_path / "ballot.db", embedder=Encoder(), llm=ScriptedLLM([facts(3)])
    ) as lib:
        for uid in "abc":
            add(lib, uid)
        lib.prepare_intents(dry_run=False)

        def run(w, second):
            model = ScriptedLLM(['{"order":[1,2,3]}', second])
            rr = DecisionReranker(model, weight=0.75, compact=True, review_weight=w)
            ret = Retriever(lib.store, Encoder(), independent=True, guided_recall=True, reranker=rr)
            hits = ret.retrieve(Query(task="chart"))
            assert len(model.calls) == (2 if w else 1)
            return hits

        baseline = run(0, "{}")
        for bad in ['{"order":[2,2,3]}', '{"order":[1]}', '{"order":[0,2,3]}', "{}"]:
            assert run(0.15, bad) == baseline
        hits = run(1, '{"order":[1,2,3]}')
        assert [c.unit.id for c in hits] == ["c", "b", "a"]
        assert hits[0].score > hits[1].score
        assert all(c.raw_score == c.score == c._retriever_score for c in hits)
        assert {c.unit.id: c.relevance for c in hits} == {c.unit.id: c.relevance for c in baseline}
        rr = DecisionReranker(ScriptedLLM([]), compact=True, review_weight=0.15)
        assert rr.review("chart", [c.unit for c in hits], ["a", "b", "c"]) is None


def test_on_demand_requires_both_disagreement_and_tight_margin():
    model = ScriptedLLM([])
    ids = [str(i) for i in range(20)]
    scores = [1.0] * 10 + [0.995] * 10
    rr = DecisionReranker(model, compact=True, review_weight=0.15, on_demand=True)
    assert rr.needs_review(ids, ids[::-1], scores, 1.0)
    assert not rr.needs_review(ids, ids, scores, 1.0)
    assert not rr.needs_review(ids, ids[::-1], scores, 0.5)
    assert not rr.needs_review(ids, ids[::-1], scores[:10], 1.0)
    assert not rr.needs_review(ids, ids[::-1], [1] * 10 + [0.9] * 10, 1.0)
    with pytest.raises(ValueError, match="on_demand"):
        DecisionReranker(model, compact=True, on_demand=True)


def test_cross_recall_keeps_guided_ranks_and_adds_distinct_points(tmp_path):
    with ExperienceLibrary.open(tmp_path / "cross.db", embedder=Encoder()) as lib:
        st = lib.store
        for j in range(76):
            uid = f"u{j:02}"
            u = add(lib, uid, when="低资源排版" if j == 75 else "print")
            pr = IntentProfile(
                subject="data",
                operation="export",
                decision_variable="format",
                source_hash=IntentProfile.fingerprint(u),
            )
            st.put_intent(uid, pr, [1, 0])
            lib.assign_decision_point(uid, f"chart {j // 2}")
        old = st.search_independent("chart", [1, 0], limit=48, guided_recall=True, node_weight=0.2)
        new = st.search_independent("chart", [1, 0], limit=60, cross_recall=True, node_weight=0.2)
        assert new[:48] == old and len(new) == 60
        nodes = [st.decision_point_for(uid).id for uid, _, _ in new]
        assert len(set(nodes[48:])) == 12 and not set(nodes[:48]) & set(nodes[48:])
        assert len(st.search_independent("chart", [1, 0], limit=51, cross_recall=True)) == 51

        def search(text, lexical=True):
            return st.search_independent(
                text, [1, 0], limit=60, cross_recall=True, node_weight=0.2, lexical=lexical
            )

        matched = search("chart 低资源")
        assert matched[:48] == old
        assert matched[48][0] == "u75"
        assert matched[48][1:] == pytest.approx(new[48][1:])
        assert matched == search("chart 低资源 低资源")
        assert search("chart 低资源", lexical=False) == search("chart", lexical=False)
        assert "u75" not in {uid for uid, _, _ in new}
        assert "u74" not in {uid for uid, _, _ in matched}
        # Same raw affinity as u75, but the average vector for u73
        # points more directly at the query despite no shared terminology.
        st.put_keys(
            "u73",
            [
                IndexKey(kind="goal", text="export u73", vector=[0, 1]),
                IndexKey(kind="guidance", text="print", vector=[0, -1]),
                IndexKey(kind="condition", text="print", vector=[0, 1]),
            ],
        )
        semantic = search("chart 低资源")
        assert semantic[:48] == old
        assert [uid for uid, _, _ in semantic[48:50]] == ["u73", "u75"]
        assert semantic[48][1:] == pytest.approx(matched[48][1:])
        assert "u73" not in {uid for uid, _, _ in search("chart", lexical=False)}
        model = ScriptedLLM(['{"order":[1,2,3,4,5,6,7,8,9,10]}'])
        rr = DecisionReranker(model, weight=0.75, compact=True, review_weight=0.15, on_demand=True)
        ret = Retriever(
            st, Encoder(), independent=True, node_weight=0.2, cross_recall=True, reranker=rr
        )
        assert len(ret.retrieve(Query(task="chart"))) == 20
        assert len(model.calls) == 1 and len(json.loads(model.calls[0].prompt)["candidates"]) == 60
        with pytest.raises(ValueError, match="independent"):
            Retriever(st, Encoder(), cross_recall=True)
        with pytest.raises(ValueError, match="compact"):
            Retriever(
                st, Encoder(), independent=True, cross_recall=True, reranker=DecisionReranker(model)
            )


def test_situation_reranking_promotes_a_close_match_only_after_valid_ballot(tmp_path):
    with ExperienceLibrary.open(tmp_path / "situations.db", embedder=Encoder()) as lib:
        for j in range(12):
            uid = f"u{j:02}"
            u = add(lib, uid, when="低资源排版" if j == 10 else "print")
            profile = IntentProfile(
                subject="data", operation="export", decision_variable="format",
                source_hash=IntentProfile.fingerprint(u),
            )
            lib.store.put_intent(uid, profile, [1, 0])

        def search(text, *, lexical=True, valid=True):
            response = '{"order":[1,2,3,4,5,6,7,8,9,10]}' if valid else '{"order":[]}'
            rr = DecisionReranker(ScriptedLLM([response]), weight=0.75, compact=True)
            ret = Retriever(
                lib.store, Encoder(), independent=True, cross_recall=True,
                intent_lexical=lexical, reranker=rr,
            )
            return {c.unit.id: c for c in ret.retrieve(Query(task=text))}

        base = search("chart")
        new = search("chart 低资源")
        assert list(base).index("u10") == 10
        assert list(new).index("u10") < 10
        assert new["u10"].relevance == base["u10"].relevance
        assert new["u10"].score - base["u10"].score == pytest.approx(0.06 * base["u00"].score)
        # The same semantic leader receives no penalty or extra vote
        # when only other candidates share the query's terminology.
        assert base["u00"].score == pytest.approx(1 / 61)
        assert new["u00"].score == pytest.approx(base["u00"].score)
        assert new["u11"].score < base["u11"].score
        assert list(search("chart 低资源", lexical=False)) == list(base)
        assert list(search("chart 低资源", valid=False)) == list(base)
