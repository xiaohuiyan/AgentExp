"""Experience retrieval: build a candidate pool. A high rank reflects only the matcher;
selection decides what, if anything, is supplied."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

import numpy as np

from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, RelationType
from agentexp.store.base import GraphStore, IndexKey, KeyKind
from agentexp.text import content_words, situation_terms
from agentexp.utilization.context import Query
from agentexp.utilization.reranking import DecisionReranker
from agentexp.utilization.rewriting import QueryRewriter, close_boundary, fuse_views

RRF_K = 60

QueryEmbeddings = dict[tuple[object, tuple[str, ...]], list[list[float]]]


def _situation_offsets(
    text: str, units: Sequence[ExperienceUnit], leaders: Sequence[str] = ()
) -> np.ndarray:
    """Bound the influence of distinctive applicability cues within a shortlist."""
    terms = situation_terms(text)
    matches = [terms & situation_terms(u.conditions.when) for u in units]
    counts = Counter(term for match in matches for term in match)
    if not counts:
        return np.zeros(len(units))
    weights = {t: math.log((len(units) + 1) / (n + 1)) for t, n in counts.items()}
    raw = np.array([sum(weights[t] for t in sorted(match)) for match in matches])
    std = raw.std()
    if std < 1e-8:
        return np.zeros(len(units))
    offsets = np.clip((raw - raw.mean()) / std, -2, 2)
    # Treat missing lexical evidence as neutral for semantic matches.
    # Do not grant another positive vote for the model's own ordering.
    if leaders:
        for j, (unit, match) in enumerate(zip(units, matches, strict=True)):
            if len(match) <= 2 and unit.id in leaders:
                offsets[j] = max(offsets[j], 0.0)
    return offsets

TASK_KEY_WEIGHTS: dict[KeyKind, float] = {
    "goal": 1.2,
    "guidance": 1.15,
    "condition": 1.15,
    "symptom": 0.95,
    "tag": 0.85,
    "task": 0.6,
}
"""Field weights for task and decision-point queries: abstracted target ``goal`` keys, guidance,
and applicability conditions lead, while raw source-task prompt keys are discounted so surface
prompt wording does not crowd out substantive matches."""

SYMPTOM_KEY_WEIGHTS: dict[KeyKind, float] = {
    "symptom": 1.5,
    "condition": 1.1,
    "guidance": 1.0,
    "goal": 0.95,
    "tag": 0.85,
    "task": 0.5,
}
"""Field weights when observed error symptoms are queried: recorded error signatures lead."""

FOCUS_KEY_WEIGHTS: dict[KeyKind, float] = {
    "goal": 1.2,
    "guidance": 1.2,
    "condition": 1.2,
    "symptom": 1.0,
    "tag": 0.85,
    "task": 0.55,
}
"""Field weights for step subgoals, ``next_action``, and explicit help requests."""

Scope = Literal["project", "general", "other"]
SCOPE_WEIGHTS: tuple[float, float, float] = (1.0, 0.85, 0.6)
"""Ranking weights for a unit of the request's own project, a general unit (no project), and
a unit of another project. Outside any project, general units count as the request's own."""


def scope_of(unit: ExperienceUnit, project: str | None) -> Scope:
    """Where the unit sits relative to the project the request is made in."""
    if unit.project is None:
        return "general"
    return "project" if unit.project == project else "other"


def scope_weight(
    unit: ExperienceUnit,
    project: str | None,
    weights: tuple[float, float, float] = SCOPE_WEIGHTS,
) -> float:
    own, general, other = weights
    scope = scope_of(unit, project)
    if scope == "project" or (scope == "general" and project is None):
        return own
    return general if scope == "general" else other


@dataclass
class Candidate:
    unit: ExperienceUnit
    score: float
    source: str = "match"
    relevance: float = 0.0
    """How well the unit matches on its own, unlike ``score``, which only orders the pool:
    the larger of its best vector similarity and the share of the request's words (of its
    focus or of its task, whichever is higher) that its index keys contain."""
    raw_score: float | None = None
    """Unscoped retrieval score before ``scope_weight``, so selection applies scope weighting
    once rather than compounding it."""
    _retriever_score: float | None = None
    library_id: str | None = None
    """Source experience library id when consulting across multiple libraries."""
    library_name: str | None = None
    """Display name of the source experience library, if known."""
    demand: int | None = None
    condition_fit: float = 0.0
    """Direct task-context affinity, separate from the inherited decision point score."""
    semantic: float | None = None
    task_similarity: float | None = None


class Retriever:
    """Hybrid lexical (FTS5/BM25) and vector matching over index keys, fused by reciprocal
    rank, then expanded along typed relations. With no embedder the match is lexical alone.
    Expansion reaches, for example, the correction linked to a matched failure even when the
    correction's own description does not resemble the request. ``search_budget`` caps how
    many units are inspected; the delivery budget is the selector's.

    When the query has a focus (subgoal, symptoms, a request for help), the focus decides and
    the task counts at ``context_weight``: the task is the same for every consultation of an
    episode, and at full weight it would hand every step the same units. Without a focus the
    task counts in full. Each of the query's decision points (``Query.points``) is searched
    as a focus of its own beside the task, which keeps its full weight unless the step has a
    focus, and a unit counts by the point it matches best rather than by the
    sum over points: summed, a unit touching several points weakly would outrank the one
    that answers a point, and the delivery budget would then drop that point's experience."""

    def __init__(
        self,
        store: GraphStore,
        embedder: Embedder | None,
        *,
        pool_size: int = 20,
        min_similarity: float = 0.3,
        expand_types: Sequence[RelationType] = (
            "fixed_by",
            "requires",
            "implemented_by",
            "alternative_to",
        ),
        max_hops: int = 1,
        search_budget: int | None = None,
        context_weight: float = 0.5,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
        project: str | None = None,
        scope_weights: tuple[float, float, float] = SCOPE_WEIGHTS,
        field_routing: bool = True,
        condition_weight: float = 0.35,
        decision_fusion: bool = False,
        independent: bool = False,
        intent_first: bool = False,
        node_weight: float = 0.0,
        expand_nodes: bool = True,
        intent_lexical: bool = True,
        reranker: DecisionReranker | None = None,
        guided_recall: bool = False,
        cross_recall: bool = False,
        rewriter: QueryRewriter | None = None,
    ) -> None:
        """``project`` is the project the request is made in: matches are weighed by scope
        (see ``scope_weight``) before the pool is cut, so the project's own units are not
        crowded out by better-matching units of other projects. ``field_routing`` weights
        index keys by ``KeyKind`` according to whether the query part carries observed
        symptoms, a step focus, or the task/decision points."""
        self.store = store
        self.embedder = embedder
        self.pool_size = pool_size
        self.min_similarity = min_similarity
        self.expand_types = list(expand_types)
        self.max_hops = max_hops
        self.search_budget = 40 if search_budget is None else search_budget
        self.cross_recall = cross_recall
        self.guided_recall = guided_recall or cross_recall
        self._guided_limit = 60 if cross_recall else 48
        self._guided_budget = self._guided_limit if search_budget is None else search_budget
        self.context_weight = context_weight
        self.include = set(include)
        self.exclude = set(exclude)
        self.project = project
        self.scope_weights = scope_weights
        self.field_routing = field_routing
        if not 0 <= condition_weight <= 1:
            raise ValueError("condition_weight must be between zero and one")
        self.condition_weight = condition_weight
        self.decision_fusion = decision_fusion
        if not 0 <= node_weight <= 1:
            raise ValueError("node_weight must be between zero and one")
        if independent and decision_fusion:
            raise ValueError("choose one member search strategy")
        self.intent_first = intent_first
        if intent_first and (reranker or rewriter or decision_fusion):
            raise ValueError("intent-first search requires local ranking")
        self.independent = independent or intent_first
        self.node_weight = node_weight
        self.expand_nodes = expand_nodes
        self.intent_lexical = intent_lexical
        if reranker and not independent:
            raise ValueError("decision reranking requires independent search")
        if self.guided_recall and not independent:
            raise ValueError("guided recall requires independent search")
        if self.guided_recall and reranker and not reranker.compact:
            raise ValueError("guided recall requires compact mode when reranking")
        self.reranker = reranker
        if rewriter and not (cross_recall and embedder and reranker):
            raise ValueError("query rewriting requires cross recall, embeddings and reranking")
        self.rewriter = rewriter
        self._rewrite_slots = 12 if search_budget is None else min(12, max(0, search_budget - 60))

    def _usable(self, unit: ExperienceUnit | None) -> TypeGuard[ExperienceUnit]:
        if unit is None or unit.id in self.exclude:
            return False
        return unit.status == "admitted" or unit.id in self.include

    def _query_parts(
        self, query: Query
    ) -> list[tuple[str, float, Mapping[KeyKind, float] | None, bool]]:
        """Build ``(text, rrf_weight, kind_weights, best_of_group)`` parts for ``query``.

        Observed symptoms route strongly to ``symptom`` keys; step subgoals / ``next_action``
        route to ``guidance`` and ``condition`` keys; decision points and the task route to
        ``TASK_KEY_WEIGHTS``."""
        has_focus = bool(query.focus_text().strip())
        task_weight = self.context_weight if has_focus else 1.0
        parts: list[tuple[str, float, Mapping[KeyKind, float] | None, bool]] = []
        symptom_text = "\n".join(s for s in query.symptoms if s.strip())
        step_text = "\n".join(
            p for p in (query.subgoal or "", query.next_action or "", query.help or "") if p.strip()
        )
        focus_queries = [q for q in query.queries if q.strip()] or [
            p for p in query.points if p.strip()
        ]
        # When both symptoms and a step subgoal/action are present on the same step, group them
        # with ``best_of_group=True`` when ``focus_queries`` is empty so a step with both does
        # not double-count against the task, while still routing each to its own KeyKind weights.
        both_step_facets = bool(symptom_text and step_text)
        if symptom_text:
            kw = SYMPTOM_KEY_WEIGHTS if self.field_routing else None
            parts.append((symptom_text, 1.0, kw, bool(focus_queries) or both_step_facets))
        if step_text:
            kw = FOCUS_KEY_WEIGHTS if self.field_routing else None
            parts.append((step_text, 1.0, kw, bool(focus_queries) or both_step_facets))
        for facet in focus_queries:
            kw = TASK_KEY_WEIGHTS if self.field_routing else None
            parts.append((facet, 1.0, kw, True))
        if query.task.strip() and task_weight > 0:
            kw = TASK_KEY_WEIGHTS if self.field_routing else None
            parts.append((query.task, task_weight, kw, False))
        return parts

    def retrieve(
        self, query: Query, *, embeddings: QueryEmbeddings | None = None
    ) -> list[Candidate]:
        parts = self._query_parts(query)
        if parts and self.embedder is not None:
            texts = tuple(part[0] for part in parts)
            key = (getattr(self.embedder, "query_cache_key", id(self.embedder)), texts)
            if embeddings is not None and key in embeddings:
                batch = embeddings[key]
            else:
                batch = embed(self.embedder, list(texts))
                if embeddings is not None:
                    embeddings[key] = batch
            vectors: list[list[float] | None] = [*batch]
        else:
            vectors = [None] * len(parts)
        fused: dict[str, float] = {}
        best_focus: dict[str, float] = {}
        similarity: dict[str, float] = {}
        task_similarity: dict[str, float] = {}
        # Use the member index for task/decision queries. Keep symptom and step
        # routing intact, along with the lexical fallback on unsupported stores.
        decision_search = getattr(self.store, "search_decision_vectors", None)
        use_decisions = self.decision_fusion and callable(decision_search) and all(
            part[2] is TASK_KEY_WEIGHTS for part in parts
        )
        fused_conditions: set[str] = set()
        independent_search = getattr(self.store, "search_independent", None)
        use_intents = self.independent and (
            self.intent_first or all(part[2] is TASK_KEY_WEIGHTS for part in parts)
        )
        if use_intents and not callable(independent_search):
            raise ValueError("independent intent search is unavailable on this store")
        guided = use_intents and self.guided_recall and self.embedder is not None
        budget = self._guided_budget if guided else self.search_budget
        # In a project, matches ranked past the pool are still read: the project's own units
        # may rank there, behind other projects' units that scope weighting moves down.
        limit = self.pool_size * 2 if self.project is None else max(
            self.pool_size * 2, budget
        )
        if guided:
            limit = max(limit, min(self._guided_limit, budget))
        best_point: dict[str, tuple[float, int]] = {}
        for (text, weight, kind_weights, take_best), vector in zip(parts, vectors, strict=True):
            similar = []
            member_route = use_intents and kind_weights is TASK_KEY_WEIGHTS
            if member_route:
                independent_hits = independent_search(
                    text, vector, limit=limit, node_weight=self.node_weight,
                    expand_nodes=self.expand_nodes, lexical=self.intent_lexical,
                    **({"include_pending": True} if self.intent_first else {}),
                    **({"guided_recall": True} if guided else {}),
                    **({"cross_recall": True} if guided and self.cross_recall else {}),
                )
                for uid, score, direct in independent_hits:
                    if vector is None or score >= self.min_similarity:
                        similar.append((uid, score))
                        similarity[uid] = max(similarity.get(uid, 0.0), min(1.0, direct))
                        if self.intent_first and vector is not None and not take_best:
                            task_similarity[uid] = min(1.0, direct)
            if vector is not None and use_decisions:
                for unit_id, score in decision_search(
                    vector, limit=limit, condition_weight=self.condition_weight
                ):
                    if score >= self.min_similarity:
                        similar.append((unit_id, score))
                        similarity[unit_id] = max(similarity.get(unit_id, 0.0), min(1.0, score))
            combined = bool(similar)
            if combined:
                fused_conditions.update(uid for uid, _ in similar)
            if vector is not None and not combined and not member_route:
                paired = getattr(self.store, "search_vectors_with_raw", None)
                if kind_weights is not None and callable(paired):
                    raw_hits, weighted_hits = paired(vector, limit=limit, kind_weights=kind_weights)
                    raw_vec_hits = dict(raw_hits)
                else:
                    raw_vec_hits = (
                        dict(self.store.search_vectors(vector, limit=limit))
                        if kind_weights is not None else None
                    )
                    weighted_hits = _search_vectors(
                        self.store, vector, limit=limit, kind_weights=kind_weights
                    )
                for unit_id, weighted_sim in weighted_hits:
                    raw_sim = (
                        raw_vec_hits.get(unit_id, min(1.0, weighted_sim))
                        if raw_vec_hits is not None
                        else weighted_sim
                    )
                    if raw_sim >= self.min_similarity:
                        similar.append((unit_id, weighted_sim))
                        similarity[unit_id] = max(similarity.get(unit_id, 0.0), min(1.0, raw_sim))
            this: dict[str, float] = {}
            lexical = []
            if (not member_route or self.intent_first) and (
                not combined or len(similar) < limit or (self.intent_first and vector is None)
            ):
                lexical = _search_lexical(self.store, text, limit=limit, kind_weights=kind_weights)
                if combined:
                    # Sparse stores can contain units without vectors. Backfill those
                    # slots without counting a shared goal twice for the same member.
                    matched = {uid for uid, _ in similar}
                    lexical = [(uid, s) for uid, s in lexical if uid not in matched]
            lexical_weight = 0.5 if combined else 0.75
            rankings = (
                ((lexical, lexical_weight), (similar, 1.0)) if similar else ((lexical, 1.0),)
            )
            for ranking, modality_weight in rankings:
                for rank, (unit_id, _) in enumerate(ranking):
                    this[unit_id] = this.get(unit_id, 0.0) + (
                        weight * modality_weight / (RRF_K + rank + 1)
                    )
            if self.intent_first and take_best and text in query.points:
                for uid, value in this.items():
                    if value > best_point.get(uid, (0, 0))[0]:
                        best_point[uid] = value, query.points.index(text)
            if take_best:
                # Decision points (or multi-facet step focus): a unit counts by the focus facet
                # it matches best rather than summing weak touches across facets.
                for unit_id, value in this.items():
                    best_focus[unit_id] = max(best_focus.get(unit_id, 0.0), value)
            else:
                for unit_id, value in this.items():
                    fused[unit_id] = fused.get(unit_id, 0.0) + value
        for unit_id, value in best_focus.items():
            fused[unit_id] = fused.get(unit_id, 0.0) + value

        words = [set(content_words(text)) for text, _, _, _ in parts]
        weights = [p[1] for p in parts]

        def details(uid: str) -> tuple[float, float]:
            if self.intent_first and similarity.get(uid, 0) > 0:
                # All three independent fields already entered the vector score.
                # Avoid decoding unrelated vector blobs for each candidate.
                return 0.0, similarity[uid]
            keys = self.store.keys(uid)
            fit = 0.0
            if self.condition_weight:
                condition = next((k for k in keys if k.kind == "condition"), None)
                if condition:
                    fit = _condition_fit(condition, words, vectors, weights)
            keyed = {
                w for key in keys if not use_intents or key.kind in ("guidance", "condition")
                for w in content_words(key.text)
            }
            if use_intents and (profile := self.store.get_intent(uid)):
                keyed.update(content_words(profile.text()))
            coverage = max((len(w & keyed) / len(w) for w in words if w), default=0.0)
            return fit, max(similarity.get(uid, 0.0), coverage)

        # Rerank a bounded shortlist, leaving room in the inspection budget for edges.
        shortlist = self.pool_size
        if guided:
            shortlist = max(shortlist, min(self._guided_limit, budget))
        elif self.condition_weight:
            shortlist += max(0, min(self.pool_size, (budget - self.pool_size) // 2))
        pool: list[Candidate] = []
        inspected = 0
        for unit_id, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            full = len(pool) >= shortlist
            if inspected >= budget or (full and self.project is None):
                break
            inspected += 1
            unit = self.store.get_unit(unit_id)
            if not self._usable(unit):
                continue
            if full and unit.project != self.project:
                continue  # past a full pool, only the project's own units can still enter
            # Guided scores already contain affinity. Defer the additional key
            # reads used for selection until the returned pool is known.
            fit, relevance = (0.0, 0.0) if guided else details(unit_id)
            if unit_id not in fused_conditions:
                score *= 1.0 + self.condition_weight * fit
            if self.intent_first:
                score *= 0.6 + 0.4 * relevance
            weighted = score * scope_weight(unit, self.project, self.scope_weights)
            pool.append(
                Candidate(
                    unit=unit,
                    score=weighted,
                    relevance=relevance,
                    raw_score=score,
                    _retriever_score=weighted,
                    condition_fit=fit,
                    semantic=(
                        similarity.get(unit_id) if self.intent_first and self.embedder else None
                    ),
                    task_similarity=task_similarity.get(unit_id),
                    demand=best_point.get(unit_id, (0, None))[1],
                )
            )
        pool.sort(key=lambda c: c.score, reverse=True)
        if use_intents and self.reranker:
            initial = {c.unit.id for c in pool[:10]}
            self._rerank(query, pool, self.reranker)
            if (
                self.rewriter and self._rewrite_slots and self.pool_size > 5 and len(pool) > 5
                and len(parts) == 1 and vectors[0] is not None and self.embedder is not None
                and self.rewriter.needed(
                    initial, [c.unit.id for c in pool[:11]], [c.score for c in pool[:11]]
                )
            ):
                routes = [self.rewriter]
                if self.rewriter.supplement and self._rewrite_slots > 5:
                    routes.append(self.rewriter.supplement)
                groups = []
                for route in routes:
                    views = route.vectors(parts[0][0], vectors[0], self.embedder)
                    hits = [
                        independent_search(
                            text, vector, limit=60, node_weight=self.node_weight,
                            expand_nodes=self.expand_nodes, lexical=False,
                        )
                        for text, vector in views
                    ]
                    ids = fuse_views(
                        hits, self.min_similarity, screen=route.on_demand, focused=route.focused,
                    )
                    groups.append(ids)
                    # Preserve original relevance whenever available. A new
                    # member can also match via the accepted paraphrases.
                    for matches in hits:
                        for uid, score, direct in matches:
                            if score >= self.min_similarity and uid not in similarity:
                                similarity[uid] = min(1.0, max(0.0, direct))
                if any(groups):
                    inspected += self._compare_views(
                        query, pool, groups[0], self.reranker, initial,
                        supplement=groups[1] if len(groups) == 2 else (),
                    )
        pool = pool[: self.pool_size]
        if guided:
            for c in pool:
                c.condition_fit, c.relevance = details(c.unit.id)
        return self._expand(pool, inspected, budget)

    def _compare_views(
        self, query: Query, pool: list[Candidate], ids: Sequence[str],
        reranker: DecisionReranker, initial: set[str],
        *, supplement: Sequence[str] = (),
    ) -> int:
        """Keep separate comparison lists and charge each unseen unit only once."""
        existing = {c.unit.id for c in pool}
        selective = self.rewriter is not None and self.rewriter.on_demand
        limit = min(self._rewrite_slots, 5) if selective else self._rewrite_slots
        inspected: set[str] = set()
        fresh: dict[str, Candidate] = {}
        tail = {c.unit.id: c for c in pool[18:]}

        def shortlist(ranked: Sequence[str]) -> list[ExperienceUnit]:
            unseen = [uid for uid in ranked if uid not in existing][:limit]
            for uid in unseen:
                if uid in inspected or len(inspected) >= self._rewrite_slots:
                    continue
                inspected.add(uid)
                unit = self.store.get_unit(uid)
                if self._usable(unit):
                    fresh[uid] = Candidate(unit=unit, score=0.0)
            extras = [fresh[uid] for uid in unseen if uid in fresh]
            if not extras:
                return []
            supported = [tail[i] for i in ranked if i in tail][:6]
            return [c.unit for c in pool[5:18] + supported + extras]

        units = shortlist(ids)
        direct = None
        if not units:
            order = []
        elif self.rewriter and self.rewriter.focused:
            match = reranker.match_guidance(query.text(), units)
            if not match:
                return len(inspected)
            order, direct = match
        else:
            order = reranker.compare_guidance(query.text(), units)
            if not order:
                return len(inspected)
        secondary = shortlist(supplement) if supplement else []
        support = reranker.match_guidance(query.text(), secondary) if secondary else None
        if not order and not support:
            return len(inspected)
        extras = list(fresh.values())
        if selective:
            self._insert_confirmed(
                pool, extras, order, query.text(), initial,
                reviewer=reranker if self.rewriter and self.rewriter.pairwise else None,
                direct=direct, support=support,
            )
        else:
            self._blend_views(pool, extras, ids, order, query.text())
        return len(inspected)

    def _insert_confirmed(
        self, pool: list[Candidate], extras: list[Candidate], order: Sequence[str],
        text: str, initial: set[str], *, reviewer: DecisionReranker | None = None,
        direct: Sequence[str] | None = None,
        support: tuple[list[str], list[str]] | None = None,
    ) -> None:
        """Insert only confirmed new members. Never reshuffle the original list."""
        fresh = {c.unit.id: c for c in extras}
        uncertain = (
            close_boundary([c.score for c in pool[:11]])
            and pool[9].unit.id not in initial
            and len(situation_terms(text) & situation_terms(pool[9].unit.conditions.when)) > 2
        )
        vulnerable = (
            uncertain and pool[9].unit.id not in order
            and (direct is None or pool[9].unit.id not in direct)
        )
        # Direct matches outside the relative prefix can challenge tenth, but
        # can never enter the tail on a single uncorroborated vote.
        ranks = {uid: rank for rank, uid in enumerate(order)}
        choices = order if direct is None else direct
        shortlisted = [(ranks.get(uid, len(order)), uid) for uid in choices if uid in fresh]
        challengers = [uid for _, uid in shortlisted] if vulnerable else []
        if support:
            relative, applicable = support
            # Preserve original winners and tail slots. Only supplement with
            # members confirmed by both the direct and relative judgments.
            added = [i for i in relative[:8] if i in fresh and i in applicable and i not in ranks]
            shortlisted.extend((relative.index(i), i) for i in added)
            if uncertain:
                tenth = pool[9].unit.id
                if tenth not in order[:6] and tenth not in relative[:6]:
                    for uid in relative[:5]:
                        if uid in fresh and uid in applicable and uid not in challengers:
                            challengers.append(uid)
        winner = None
        # Decide eligibility before spending a model call. A relative
        # preference must never override the original confidence guards.
        if reviewer and challengers and self.pool_size >= 10:
            incumbent = pool[9].unit
            incumbent_weight = scope_weight(incumbent, self.project, self.scope_weights)
            kept = [c.unit.title for c in pool[:9]]
            compared = 0
            for uid in challengers:
                unit = fresh[uid].unit
                weight = scope_weight(unit, self.project, self.scope_weights)
                if weight <= 0 or weight < incumbent_weight:
                    continue
                if compared >= 2:
                    break
                compared += 1
                if reviewer.wins_pair(text, unit, incumbent, kept):
                    winner = uid
                    break
        elif reviewer is None and vulnerable and order:
            winner = order[0]
        inserted = 0
        # Reserve the first slot for a confirmed winner even when the initial
        # listwise comparison placed it outside the first eight.
        shortlisted.sort(key=lambda entry: (
            entry[1] != winner, bool(support) and entry[1] not in ranks, entry[0],
        ))
        # A supplemental winner must not consume either of two confirmed
        # primary insertions. Reserve a third place only for that collision.
        reserve = (
            support is not None and winner is not None and winner not in order[:8]
            and len(fresh.keys() & set(order[:8])) >= 2
        )
        for rank, uid in shortlisted:
            if rank >= 8 and uid != winner:
                continue
            candidate = fresh[uid]
            place = 9 if uid == winner else 10 + rank
            place = min(place, len(pool))
            weight = scope_weight(candidate.unit, self.project, self.scope_weights)
            if weight <= 0 or (place < len(pool) and weight < scope_weight(
                pool[place].unit, self.project, self.scope_weights
            )):
                continue
            # Interpolate only the new score. Existing scores remain comparable
            # to searches that skipped or failed the optional comparison.
            upper = pool[place - 1].score
            lower = pool[place].score if place < len(pool) else 0.0
            candidate.score = candidate._retriever_score = (upper + lower) / 2
            candidate.raw_score = candidate.score / weight
            pool.insert(place, candidate)
            inserted += 1
            if inserted == (3 if reserve else 2):
                break

    def _blend_views(
        self, pool: list[Candidate], extras: list[Candidate], ids: Sequence[str],
        order: Sequence[str], text: str,
    ) -> None:
        """Combine original rank, expression support and guidance below the protected prefix."""
        positions = {uid: n for n, uid in enumerate(order)}
        support = {uid: n for n, uid in enumerate(ids)}
        ceiling = pool[4].score
        tail = pool[5:] + extras
        for n, c in enumerate(tail):
            uid = c.unit.id
            prior = min(n, 24)
            vote = positions.get(uid, 12 + prior)
            view = min(support.get(uid, 40), 40)
            raw = ceiling * (
                0.40 * 20 / (21 + prior) + 0.45 * 20 / (21 + vote) + 0.15 * 20 / (21 + view)
            )
            c.raw_score = raw
            c.score = raw * scope_weight(c.unit, self.project, self.scope_weights)
            c._retriever_score = c.score
        ranked = sorted(tail, key=lambda c: c.score, reverse=True)
        # A paraphrase can omit a constraint. Keep the original top ten
        # unless a challenger also wins a strong vote on actual guidance.
        # Protect semantic matches that have little surface evidence.
        terms = situation_terms(text)
        original = {c.unit.id for c in pool[:10]}
        fused = {c.unit.id for c in ranked[:5]}
        new = {c.unit.id for c in extras}
        challenger = next(
            (uid for uid in order[:3] if uid not in original and (
                uid in fused or (uid in new and uid == order[0])
            )), None,
        )
        if challenger and len(pool) >= 10:
            for c in reversed(pool[5:10]):
                if len(terms & situation_terms(c.unit.conditions.when)) > 2:
                    original.remove(c.unit.id)
                    original.add(challenger)
                    break
        # Keep scores monotonically aligned with the constrained order.
        slots = [c.score for c in ranked]
        ranked.sort(key=lambda c: c.unit.id not in original)
        for c, score in zip(ranked, slots, strict=True):
            weight = scope_weight(c.unit, self.project, self.scope_weights)
            c.score = c._retriever_score = score
            c.raw_score = score / weight if weight else 0.0
        pool[5:] = ranked

    def _rerank(
        self, query: Query, pool: list[Candidate], reranker: DecisionReranker
    ) -> None:
        shortlist = pool[:self._guided_limit] if self.guided_recall else pool[:30]
        order = reranker.order(query.text(), [c.unit for c in shortlist])
        if order is None:
            return
        positions = {uid: n for n, uid in enumerate(order, 1)}
        # Blend raw reciprocal ranks on the same scale even for multi-part queries.
        # Preserve scope and the independent relevance/condition measurements.
        peak = max(c.raw_score or 0.0 for c in shortlist)
        offsets = np.zeros(len(shortlist))
        if self.cross_recall and self.intent_lexical and len(shortlist) > 10:
            offsets = _situation_offsets(query.text(), [c.unit for c in shortlist], order[:10])
        for j, c in enumerate(shortlist):
            model_score = peak * (RRF_K + 1) / (RRF_K + positions[c.unit.id])
            initial = (c.raw_score or 0.0) + 0.12 * peak * float(offsets[j])
            c.raw_score = (
                (1 - reranker.weight) * initial + reranker.weight * model_score
            )
        if reranker.needs_review(
            [c.unit.id for c in shortlist], order, [c.raw_score or 0.0 for c in shortlist], peak
        ):
            review = reranker.review(query.text(), [c.unit for c in shortlist], order)
            if review:
                # A second ballot can promote actionable advice. Keep the rest
                # in blended order and apply the project scope only at the end.
                ranked = sorted(shortlist, key=lambda c: c.raw_score or 0.0, reverse=True)
                seen = set(review)
                review.extend(c.unit.id for c in ranked if c.unit.id not in seen)
                priorities = {uid: n for n, uid in enumerate(review, 1)}
                w = reranker.review_weight
                for c in shortlist:
                    score = peak * (RRF_K + 1) / (RRF_K + priorities[c.unit.id])
                    c.raw_score = (1 - w) * (c.raw_score or 0.0) + w * score
        for c in shortlist:
            raw = c.raw_score or 0.0
            c.score = raw * scope_weight(c.unit, self.project, self.scope_weights)
            c._retriever_score = c.score
        pool[:len(shortlist)] = sorted(shortlist, key=lambda c: c.score, reverse=True)

    def _expand(self, pool: list[Candidate], inspected: int, budget: int) -> list[Candidate]:
        if inspected >= budget or not self.expand_types or not pool:
            return pool
        seen = {c.unit.id for c in pool}
        frontier = list(pool)
        for _ in range(self.max_hops):
            next_frontier: list[Candidate] = []
            for parent in frontier:
                types = self._neighbors(parent.unit.id)
                for dst in types:
                    if dst in seen or inspected >= budget:
                        continue
                    inspected += 1
                    seen.add(dst)
                    unit = self.store.get_unit(dst)
                    if self._usable(unit):
                        parent_raw = (
                            parent.raw_score if parent.raw_score is not None else parent.score
                        )
                        raw = parent_raw * 0.8
                        weighted = raw * scope_weight(unit, self.project, self.scope_weights)
                        child = Candidate(
                            unit=unit,
                            score=weighted,
                            source=f"via {types[dst]} from {parent.unit.id}",
                            raw_score=raw,
                            _retriever_score=weighted,
                        )
                        pool.append(child)
                        next_frontier.append(child)
            frontier = next_frontier
        return pool

    def _neighbors(self, unit_id: str) -> dict[str, RelationType]:
        """Related units to expand to, with the relation reaching them. ``alternative_to``
        holds both ways; the others are followed from source to target."""
        found: dict[str, RelationType] = {
            r.dst: r.type for r in self.store.relations(unit_id, types=self.expand_types)
        }
        if "alternative_to" in self.expand_types:
            for r in self.store.relations(unit_id, types=["alternative_to"], direction="in"):
                found.setdefault(r.src, r.type)
        return found


def _condition_fit(
    key: IndexKey,
    requests: list[set[str]],
    vectors: list[list[float] | None],
    weights: list[float],
) -> float:
    """Best query-part match on the member's own condition, without a new model call."""
    terms = set(content_words(key.text))
    best = 0.0
    for words, vector, weight in zip(requests, vectors, weights, strict=True):
        lexical = len(words & terms) / len(words) if words else 0.0
        fit = lexical
        if vector is not None and key.vector and len(vector) == len(key.vector):
            a, b = np.asarray(vector), np.asarray(key.vector)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm > 0:
                cosine = max(0.0, min(1.0, float(a @ b / norm)))
                fit = 0.7 * cosine + 0.3 * lexical
        best = max(best, weight * fit)
    return best


def _search_lexical(
    store: GraphStore,
    text: str,
    *,
    limit: int,
    kind_weights: Mapping[KeyKind, float] | None,
) -> list[tuple[str, float]]:
    if kind_weights is None:
        return store.search_lexical(text, limit=limit)
    try:
        return store.search_lexical(text, limit=limit, kind_weights=kind_weights)
    except TypeError:  # custom GraphStore implementing the pre-Phase-2 signature
        return store.search_lexical(text, limit=limit)


def _search_vectors(
    store: GraphStore,
    vector: Sequence[float],
    *,
    limit: int,
    kind_weights: Mapping[KeyKind, float] | None,
) -> list[tuple[str, float]]:
    if kind_weights is None:
        return store.search_vectors(vector, limit=limit)
    try:
        return store.search_vectors(vector, limit=limit, kind_weights=kind_weights)
    except TypeError:  # custom GraphStore implementing the pre-Phase-2 signature
        return store.search_vectors(vector, limit=limit)
