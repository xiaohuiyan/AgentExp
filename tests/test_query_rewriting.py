import json
from functools import cache

import pytest

from agentexp import Conditions, ExperienceUnit, Lesson
from agentexp.llm.base import ScriptedLLM
from agentexp.utilization.context import Query
from agentexp.utilization.reranking import DecisionReranker
from agentexp.utilization.retrieval import Candidate, Retriever
from agentexp.utilization.rewriting import QueryRewriter, fuse_views


class Encoder:
    name = "views"

    def __init__(self):
        self.calls = []

    def embed(self, texts):
        self.calls.append(texts)
        return [[1, 0] if text == "question" else [0.8, 0.6] for text in texts]


class Store:
    def __init__(self):
        self.hits = []

    def search_independent(self, text, vector, **kwargs):
        self.hits.append((text, kwargs))
        start = 0 if text == "question" else 55
        end = 60 if text == "question" else 80
        return [(f"u{i:02}", .8, .7) for i in range(start, end)]

    @staticmethod
    @cache
    def get_unit(uid):
        return ExperienceUnit(
            id=uid, title=uid, goal="goal", guidance=Lesson(text="advice"),
            conditions=Conditions(when="case"), status="admitted",
        )

    def get_intent(self, uid):
        return None

    def keys(self, uid):
        return []


VIEWS = '{"technical":"alternate","situation":"context"}'
ORDER = json.dumps({"order": list(range(1, 13))})


def test_query_only_and_deduplication():
    llm = ScriptedLLM(['{"technical":" question ", "situation":"context"}',
                       '{"technical":"Term","situation":"term"}', 'invalid'])
    rw = QueryRewriter(llm, focused=False)
    assert rw.rewrite("question") == ["context"]
    assert json.loads(llm.calls[0].prompt) == {"query": "question"}
    assert rw.rewrite("test") == ["Term"]
    assert rw.rewrite("test") == []
    assert rw.rewrite(" ") == rw.rewrite("a" * 1201) == []
    assert len(llm.calls) == 3


@pytest.mark.parametrize("bad", [[0, 0], [0, 1], [1], [float("nan"), 0], ["bad"]])
def test_ignore_drift_and_invalid_vectors(bad):
    enc = Encoder()
    enc.embed = lambda texts: [bad, [1, 0]]
    rw = QueryRewriter(ScriptedLLM([VIEWS]), focused=False)
    assert rw.vectors("question", [1, 0], enc) == [("context", [1, 0])]


def test_embedding_failure_keeps_original():
    def unavailable(texts):
        raise RuntimeError("unavailable")

    enc = Encoder()
    enc.embed = unavailable
    assert QueryRewriter(ScriptedLLM([VIEWS]), focused=False).vectors("question", [1, 0], enc) == []


def test_grounded_rewrite_restores_constraints_without_documents():
    text = "只能用8个样本，不能微调，怎样评估跨域误差？"
    response = dict(decision="评估跨域误差", constraints=["不能微调"],
                    technical="领域偏移评测", situation="部署前如何检查泛化")
    model = ScriptedLLM([json.dumps(response)])
    variants = QueryRewriter(model, focused=True).rewrite(text)
    assert len(variants) == 2
    assert all(all(s in v for s in ["只能用8个样本", "不能微调", "评估跨域误差"])
               for v in variants)
    assert json.loads(model.calls[0].prompt) == {"query": text}


@pytest.mark.parametrize("span", ["允许微调", " ", "评估跨域误差的方案"])
def test_grounding_rejects_fabricated_quotes(span):
    response = dict(decision="评估跨域误差", constraints=[span],
                    technical="评测", situation="测试")
    assert not QueryRewriter(ScriptedLLM([json.dumps(response)]), focused=True).rewrite(
        "不能微调，怎样评估跨域误差？"
    )


@pytest.mark.parametrize("direct", [[0], [1, 1], [3], [True], ["1"]])
def test_direct_match_rejects_invalid_references(direct):
    rr = DecisionReranker(ScriptedLLM([json.dumps({"order": [1, 2], "direct": direct})]))
    assert rr.match_guidance("test", [Store.get_unit("a"), Store.get_unit("b")]) is None


def test_direct_match_distinguishes_empty_from_invalid():
    rr = DecisionReranker(ScriptedLLM(['{"direct":[],"order":[1,2]}']))
    assert rr.match_guidance("test", [Store.get_unit("a"), Store.get_unit("b")]) == (
        ["b", "a"], []
    )


def test_focused_fusion_discounts_weak_member_match():
    hits = [[("parent", .82, .32), ("direct", .8, .79)]]
    assert fuse_views(hits, .3, screen=True, focused=True) == ["direct", "parent"]
    assert fuse_views(hits, .3, screen=True) == ["parent", "direct"]


def test_reciprocal_rank_fusion():
    assert fuse_views([
        [("a", .8, .7), ("b", .7, .7)], [("c", .2, .1), ("b", .8, .6)]
    ], .3) == ["b", "a"]


def retrieve(*, rewrite=True, response=ORDER, budget=None, on_demand=False, first=ORDER,
             pairwise=True, votes=()):
    store, enc = Store(), Encoder()
    llm = ScriptedLLM([first, response, *votes])
    rr = DecisionReranker(llm, weight=.75, compact=True)
    views = json.dumps(dict(json.loads(VIEWS), decision="question", constraints=[]))
    rw = QueryRewriter(
        ScriptedLLM([views]), on_demand=on_demand, pairwise=pairwise, focused=True,
    ) if rewrite else None
    ret = Retriever(
        store, enc, independent=True, cross_recall=True, expand_types=[], reranker=rr,
        rewriter=rw, search_budget=budget, exclude=["u60"],
    )
    return ret.retrieve(Query(task="question")), store, enc, llm


def test_protected_prefix_and_bounded_expansion():
    baseline, *_ = retrieve(rewrite=False)
    result, store, enc, llm = retrieve()
    assert result[:5] == baseline[:5]
    assert len({c.unit.id for c in result}) == 20
    assert enc.calls == [["question"], ["alternate", "context"]]
    assert len(store.hits) == 3 and not any(kw["lexical"] for _, kw in store.hits[1:])
    new = [c for c in result if c.unit.id >= "u60"]
    assert new and all("u60" < c.unit.id < "u72" and c.relevance >= .7 for c in new)
    request = json.loads(llm.calls[1].prompt)
    assert request["query"] == "question" and len(request["candidates"]) <= 31
    assert all(row[1] not in {c.unit.id for c in baseline[:5]} for row in request["candidates"])


def test_comparison_failure_and_tight_budget():
    baseline, *_ = retrieve(rewrite=False)
    assert retrieve(response='{"order":[2,2]}')[0] == baseline
    limited, store, enc, llm = retrieve(budget=60)
    assert limited == baseline
    assert len(store.hits) == len(enc.calls) == len(llm.calls) == 1
    with pytest.raises(ValueError, match="cross recall"):
        Retriever(Store(), Encoder(), rewriter=QueryRewriter(ScriptedLLM([])))


def test_guidance_winner_can_enter_top_ten_without_displacing_paraphrase():
    def candidate(j):
        unit = Store.get_unit(f"u{j:02}").model_copy(deep=True)
        if j != 9:
            unit.conditions.when = "parallel sentence mining"
        return Candidate(unit=unit, score=1 / (61 + j))

    pool = [candidate(j) for j in range(60)]
    extras = [candidate(j) for j in range(60, 72)]
    order = [c.unit.id for c in reversed(extras)]
    ret = Retriever(Store(), Encoder())
    ret._blend_views(pool, extras, list(reversed(order)), order, "parallel sentence mining")
    ids = [c.unit.id for c in pool]
    assert ids[:5] == ["u00", "u01", "u02", "u03", "u04"]
    assert "u09" in ids[:10] and "u71" in ids[:10] and "u08" not in ids[:10]
    assert len(set(ids)) == 72
    assert [c.score for c in pool] == sorted([c.score for c in pool], reverse=True)


def test_confident_search_skips_generation_and_embedding():
    baseline, *_ = retrieve(rewrite=False)
    result, store, enc, llm = retrieve(on_demand=True)
    assert result == baseline
    assert len(store.hits) == len(enc.calls) == len(llm.calls) == 1
    uncertain = json.dumps({"order": list(range(14, 26))})
    result, store, enc, llm = retrieve(on_demand=True, first=uncertain, pairwise=False)
    original, *_ = retrieve(rewrite=False, first=uncertain)
    assert len(store.hits) == 3 and len(enc.calls) == len(llm.calls) == 2
    assert result[:10] == original[:10]
    new = [c for c in result if c.unit.id >= "u60"]
    assert 0 < len(new) <= 2 and all(c.unit.id <= "u64" for c in new)
    retained = [c for c in result if c not in new]
    assert retained == original[:len(retained)]


def test_rewrite_trigger_requires_disagreement_or_uncertain_boundary():
    rw = QueryRewriter(ScriptedLLM([]))
    ids = [str(i) for i in range(11)]
    separated = [1.] * 10 + [.9]
    tight = [1.] * 10 + [.995]
    assert rw.needed(set(ids[:5]), ids, separated)
    assert not rw.needed(set(ids[:6]), ids, separated)
    assert rw.needed(set(ids[:6]), ids, tight)
    assert not rw.needed(set(ids[:7]), ids, tight)
    assert rw.needed(set(ids), ids[:9], tight[:9])


def test_focused_matching_is_opt_in_and_requires_pairwise_on_demand():
    model = ScriptedLLM([VIEWS])
    assert QueryRewriter(model).rewrite("question") == ["alternate", "context"]
    assert QueryRewriter(model, focused=True).focused
    assert not QueryRewriter(model, focused=True, on_demand=False).focused
    assert not QueryRewriter(model, focused=True, pairwise=False).focused


@pytest.mark.parametrize("option", [
    {"focused": True}, {"on_demand": False}, {"pairwise": False},
])
def test_supplement_requires_original_pairwise_route(option):
    with pytest.raises(ValueError, match="supplement"):
        QueryRewriter(ScriptedLLM([]), supplement=True, **option)


@pytest.mark.parametrize("budget,expected", [(60, 0), (65, 5), (66, 6), (70, 9)])
def test_supplement_preserves_first_budget_and_reads_overlap_once(budget, expected):
    class SplitStore(Store):
        def __init__(self):
            super().__init__()
            self.seen = []

        def get_unit(self, uid):
            self.seen.append(uid)
            return Store.get_unit(uid)

        def search_independent(self, text, vector, **kwargs):
            if text.startswith("grounded"):
                return [(f"u{i:02}", .8, .7) for i in range(64, 80)]
            return super().search_independent(text, vector, **kwargs)

    store = SplitStore()
    focused = json.dumps(dict(technical="grounded", situation="grounded", decision="question",
                              constraints=[]))
    generator = ScriptedLLM([VIEWS, focused])
    first = json.dumps({"order": list(range(14, 26))})
    direct = json.dumps(dict(json.loads(ORDER), direct=[1, 2, 3]))
    model = ScriptedLLM([first, ORDER, direct])
    ret = Retriever(
        store, Encoder(), independent=True, cross_recall=True, expand_types=[],
        reranker=DecisionReranker(model, weight=.75, compact=True),
        rewriter=QueryRewriter(generator, supplement=True), search_budget=budget,
    )
    results = ret.retrieve(Query(task="question"))
    assert [i for i in store.seen if i >= "u60"] == [
        f"u{j:02}" for j in range(60, 60 + expected)
    ]
    assert len(generator.calls) == (0 if budget == 60 else 1 if budget == 65 else 2)
    assert len({c.unit.id for c in results}) == len(results) == 20
    if expected:
        assert {"u64", "u63"} <= {c.unit.id for c in results}


def test_screen_uses_rank_or_corroborating_expression():
    first = [(str(i), .73, .7) for i in range(1, 51)]
    second = [(f"x{i}", .71, .7) for i in range(19)] + [
        ("16", .6, .6), ("41", .62, .6), ("18", .1, .1)
    ]
    chosen = fuse_views([first, second], .3, screen=True)
    assert {"15", "16", "x14"} <= set(chosen)
    assert not {"17", "18", "41", "x15"}.intersection(chosen)


@pytest.mark.parametrize("reason", ["original", "guidance", "margin", "paraphrase", "weak_vote", "none"])
def test_replace_only_uncertain_tenth_with_new_guidance_winner(reason):
    pool = [Candidate(Store.get_unit(f"u{j:02}").model_copy(deep=True), 1 - .005 * j)
            for j in range(20)]
    if reason != "paraphrase":
        pool[9].unit.conditions.when = "parallel sentence mining"
    if reason == "margin":
        for c in pool[10:]:
            c.score -= .1
    order = ["u60", "u07"]
    if reason == "weak_vote":
        order.reverse()
    if reason == "guidance":
        order.append("u09")
    original = list(pool)
    initial = {"u09"} if reason == "original" else set()
    ret = Retriever(Store(), Encoder())
    ret._insert_confirmed(pool, [Candidate(Store.get_unit("u60"), 0)], order,
                          "parallel sentence mining", initial)
    assert pool[:9] == original[:9]
    assert (pool[9].unit.id == "u60") == (reason == "none")
    assert [c for c in pool if c.unit.id != "u60"] == original
    assert [c.score for c in pool] == sorted([c.score for c in pool], reverse=True)
    if reason in {"original", "guidance", "margin", "paraphrase"}:
        model = ScriptedLLM([WIN_A, WIN_B])
        checked = original.copy()
        ret._insert_confirmed(
            checked, [Candidate(Store.get_unit("u60"), 0)], order, "parallel sentence mining",
            initial, reviewer=DecisionReranker(model),
        )
        assert not model.calls and checked[:10] == original[:10]


WIN_A = '{"a":3,"b":1,"winner":"A"}'
WIN_B = '{"a":1,"b":3,"winner":"B"}'
TIE = '{"a":2,"b":2,"winner":"tie"}'


@pytest.mark.parametrize("guard", ["initial", "primary", "secondary", "margin", "sparse", "none"])
def test_supplement_can_challenge_direct_but_not_strong_incumbent(guard):
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    original = [c.unit.id for c in pool]
    if guard != "sparse":
        pool[9].unit = pool[9].unit.model_copy(deep=True)
        pool[9].unit.conditions.when = "parallel sentence mining"
    if guard == "margin":
        pool[9].score += .02
    initial = {"u09"} if guard == "initial" else set()
    primary = ["u09"] if guard == "primary" else original[10:17] + ["u09"]
    secondary = ["u60", "u09"] if guard == "secondary" else ["u60"]
    model = ScriptedLLM([WIN_A, WIN_B])
    Retriever(Store(), Encoder())._insert_confirmed(
        pool, [Candidate(Store.get_unit("u60"), 0)], primary, "parallel sentence mining",
        initial, reviewer=DecisionReranker(model), support=(secondary, ["u09", "u60"]),
    )
    assert [c.unit.id for c in pool[:9]] == original[:9]
    assert len(model.calls) == (2 if guard == "none" else 0)
    assert pool[9].unit.id == ("u60" if guard == "none" else "u09")


def test_original_pair_winner_survives_a_supplemental_ballot():
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    pool[9].unit = pool[9].unit.model_copy(deep=True)
    pool[9].unit.conditions.when = "parallel sentence mining"
    model = ScriptedLLM([WIN_A, WIN_B])
    Retriever(Store(), Encoder())._insert_confirmed(
        pool, [Candidate(Store.get_unit(i), 0) for i in ["u60", "u61", "u62"]],
        ["u60"], "parallel sentence mining", set(), reviewer=DecisionReranker(model),
        support=(["u61", "u62", "u09"], ["u61", "u09"]),
    )
    assert pool[9].unit.id == "u60" and len(model.calls) == 2
    assert "u61" in {c.unit.id for c in pool[:20]}
    assert "u62" not in {c.unit.id for c in pool}


def test_supplemental_winner_does_not_consume_confirmed_original_slots():
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    pool[9].unit = pool[9].unit.model_copy(deep=True)
    pool[9].unit.conditions.when = "parallel sentence mining"
    model = ScriptedLLM([WIN_A, WIN_B])
    Retriever(Store(), Encoder())._insert_confirmed(
        pool, [Candidate(Store.get_unit(f"u{i}"), 0) for i in range(60, 64)],
        ["u10", "u11", "u60", "u61", "u12", "u13", "u09"],
        "parallel sentence mining", set(), reviewer=DecisionReranker(model),
        support=(["u62", "u63"], ["u62", "u63"]),
    )
    assert pool[9].unit.id == "u62"
    assert [c.unit.id for c in pool[:20] if c.unit.id >= "u60"] == ["u62", "u60", "u61"]


@pytest.mark.parametrize("incumbent", [True, False])
def test_focus_shortlist_does_not_require_rank_and_protects_direct_incumbent(incumbent):
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    pool[9].unit = pool[9].unit.model_copy(deep=True)
    pool[9].unit.conditions.when = "parallel sentence mining"
    extras = [Candidate(Store.get_unit(f"u{j:02}"), 0) for j in range(60, 63)]
    order = ["u60", *[c.unit.id for c in pool[10:]]]
    direct = ["u61", "u62"] + (["u09"] if incumbent else [])
    model = ScriptedLLM([WIN_A, WIN_B])
    Retriever(Store(), Encoder())._insert_confirmed(
        pool, extras, order, "parallel sentence mining", set(),
        reviewer=DecisionReranker(model), direct=direct,
    )
    assert pool[9].unit.id == ("u09" if incumbent else "u61")
    assert len(model.calls) == (0 if incumbent else 2)
    assert not {"u60", "u62"}.intersection(c.unit.id for c in pool)


def test_protected_tenth_skips_pair_calls_entirely():
    first = json.dumps({"order": list(range(14, 26))})
    old, *_ = retrieve(on_demand=True, first=first, pairwise=False)
    response = json.dumps(dict(json.loads(ORDER), direct=list(range(1, 13))))
    new, _, enc, llm = retrieve(
        on_demand=True, first=first, response=response, votes=[WIN_A, WIN_B],
    )
    assert len(llm.calls) == 2 and len(enc.calls) == 2
    assert new == old


@pytest.mark.parametrize("responses", [
    [TIE], [WIN_B], ["invalid"], ['{"a":4,"b":0,"winner":"A"}'],
    ['{"a":"3","b":0,"winner":"A"}'], ['{"a":1,"b":2,"winner":"A"}'],
    [WIN_A, WIN_A], [WIN_A, TIE], [WIN_A, "invalid"],
    [WIN_A, '{"a":2,"b":2,"winner":"B"}'],
])
def test_pairwise_abstains_on_ties_position_bias_and_invalid_votes(responses):
    model = ScriptedLLM(responses)
    rr = DecisionReranker(model)
    assert not rr.wins_pair(
        "request", Store.get_unit("left"), Store.get_unit("right"), []
    )
    assert len(model.calls) == len(responses)


def test_pairwise_requires_direct_help_in_both_directions():
    weaker = ['{"a":2,"b":1,"winner":"A"}', '{"a":1,"b":2,"winner":"B"}']
    units = Store.get_unit("c"), Store.get_unit("i")
    rr = DecisionReranker(ScriptedLLM(['{"a":1,"b":0,"winner":"A"}']))
    assert not rr.wins_pair("request", *units, [])
    assert len(rr.llm.calls) == 1
    rr = DecisionReranker(ScriptedLLM(weaker))
    assert rr.wins_pair("request", *units, [])


def test_pairwise_swaps_order_and_never_exposes_origins_or_scores():
    model = ScriptedLLM([WIN_A, WIN_B])
    rr = DecisionReranker(model)
    assert rr.wins_pair(
        "request", Store.get_unit("c"), Store.get_unit("i"), ["topic"]
    )
    x, y = [json.loads(c.prompt) for c in model.calls]
    assert set(x) == set(y) == {"query", "kept", "A", "B"}
    assert x["A"] == y["B"] and x["B"] == y["A"]
    assert x["kept"] == y["kept"] == ["topic"]
    assert x["query"] == y["query"] == "request"


def test_pairwise_promotes_second_challenger_once_and_preserves_original_order():
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    pool[9].unit = pool[9].unit.model_copy(deep=True)
    pool[9].unit.conditions.when = "parallel sentence mining"
    extras = [Candidate(Store.get_unit(f"u{j:02}"), 0) for j in range(60, 63)]
    order = ["u60", *[c.unit.id for c in pool[10:18]], "u61", "u62"]
    ret = Retriever(Store(), Encoder())
    original = list(pool)
    rr = DecisionReranker(ScriptedLLM([TIE, WIN_A, WIN_B]))
    ret._insert_confirmed(
        pool, extras, order, "parallel sentence mining", set(), reviewer=rr
    )
    assert pool[:9] == original[:9]
    assert pool[9].unit.id == "u61" and len(rr.llm.calls) == 3
    assert [c for c in pool if c not in extras] == original
    assert len(pool) == 22 and len({c.unit.id for c in pool}) == 22
    assert [c.score for c in pool] == sorted([c.score for c in pool], reverse=True)


def test_pairwise_checks_at_most_two_and_keeps_tenth_on_uncertainty():
    pool = [Candidate(Store.get_unit(f"u{j:02}"), 1 - .005 * j) for j in range(20)]
    pool[9].unit = pool[9].unit.model_copy(deep=True)
    pool[9].unit.conditions.when = "parallel sentence mining"
    original = list(pool)
    extras = [Candidate(Store.get_unit(f"u{j:02}"), 0) for j in range(60, 63)]
    rr = DecisionReranker(ScriptedLLM([TIE, TIE, WIN_A, WIN_B]))
    ret = Retriever(Store(), Encoder())
    ret._insert_confirmed(
        pool, extras, [c.unit.id for c in extras], "parallel sentence mining", set(), reviewer=rr
    )
    assert len(rr.llm.calls) == 2
    assert pool[:10] == original[:10]
