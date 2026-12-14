"""Experience retrieval: build a candidate pool. A high rank reflects only the matcher;
selection decides what, if anything, is supplied."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

import numpy as np

from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, RelationType
from agentexp.store.base import GraphStore, IndexKey, KeyKind
from agentexp.text import content_words
from agentexp.utilization.context import Query
from agentexp.utilization.reranking import DecisionReranker

RRF_K = 60

QueryEmbeddings = dict[tuple[object, tuple[str, ...]], list[list[float]]]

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
    condition_fit: float = 0.0
    """Direct task-context affinity, separate from the inherited decision point score."""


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
        node_weight: float = 0.0,
        expand_nodes: bool = True,
        intent_lexical: bool = True,
        reranker: DecisionReranker | None = None,
        guided_recall: bool = False,
        cross_recall: bool = False,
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
        self.independent = independent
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
        # When both symptoms and a step subgoal/action are present on the same step, group them
        # with ``best_of_group=True`` when ``query.points`` is empty so a step with both does
        # not double-count against the task, while still routing each to its own KeyKind weights.
        both_step_facets = bool(symptom_text and step_text)
        if symptom_text:
            kw = SYMPTOM_KEY_WEIGHTS if self.field_routing else None
            parts.append((symptom_text, 1.0, kw, bool(query.points) or both_step_facets))
        if step_text:
            kw = FOCUS_KEY_WEIGHTS if self.field_routing else None
            parts.append((step_text, 1.0, kw, bool(query.points) or both_step_facets))
        for point in query.points:
            if point.strip():
                kw = TASK_KEY_WEIGHTS if self.field_routing else None
                parts.append((point, 1.0, kw, True))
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
        # Use the member index for task/decision queries. Keep symptom and step
        # routing intact, along with the lexical fallback on unsupported stores.
        decision_search = getattr(self.store, "search_decision_vectors", None)
        use_decisions = self.decision_fusion and callable(decision_search) and all(
            part[2] is TASK_KEY_WEIGHTS for part in parts
        )
        fused_conditions: set[str] = set()
        independent_search = getattr(self.store, "search_independent", None)
        use_intents = self.independent and all(part[2] is TASK_KEY_WEIGHTS for part in parts)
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
        for (text, weight, kind_weights, take_best), vector in zip(parts, vectors, strict=True):
            similar = []
            if use_intents:
                independent_hits = independent_search(
                    text, vector, limit=limit, node_weight=self.node_weight,
                    expand_nodes=self.expand_nodes, lexical=self.intent_lexical,
                    **({"guided_recall": True} if guided else {}),
                    **({"cross_recall": True} if guided and self.cross_recall else {}),
                )
                for uid, score, direct in independent_hits:
                    if vector is None or score >= self.min_similarity:
                        similar.append((uid, score))
                        similarity[uid] = max(similarity.get(uid, 0.0), min(1.0, direct))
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
            if vector is not None and not combined and not use_intents:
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
            if not use_intents and (not combined or len(similar) < limit):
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
            weighted = score * scope_weight(unit, self.project, self.scope_weights)
            pool.append(
                Candidate(
                    unit=unit,
                    score=weighted,
                    relevance=relevance,
                    raw_score=score,
                    _retriever_score=weighted,
                    condition_fit=fit,
                )
            )
        pool.sort(key=lambda c: c.score, reverse=True)
        if use_intents and self.reranker:
            self._rerank(query, pool, self.reranker)
        pool = pool[: self.pool_size]
        if guided:
            for c in pool:
                c.condition_fit, c.relevance = details(c.unit.id)
        return self._expand(pool, inspected, budget)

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
        for c in shortlist:
            model_score = peak * (RRF_K + 1) / (RRF_K + positions[c.unit.id])
            c.raw_score = (
                (1 - reranker.weight) * (c.raw_score or 0.0) + reranker.weight * model_score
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
        if not self.expand_types or not pool:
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
