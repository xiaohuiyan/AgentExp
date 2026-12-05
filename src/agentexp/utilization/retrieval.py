"""Experience retrieval: build a candidate pool. A high rank reflects only the matcher;
selection decides what, if anything, is supplied."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Literal, TypeGuard

from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, RelationType
from agentexp.store.base import GraphStore
from agentexp.text import content_words
from agentexp.utilization.context import Query

RRF_K = 60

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
        search_budget: int = 40,
        context_weight: float = 0.5,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
        project: str | None = None,
        scope_weights: tuple[float, float, float] = SCOPE_WEIGHTS,
    ) -> None:
        """``project`` is the project the request is made in: matches are weighed by scope
        (see ``scope_weight``) before the pool is cut, so the project's own units are not
        crowded out by better-matching units of other projects."""
        self.store = store
        self.embedder = embedder
        self.pool_size = pool_size
        self.min_similarity = min_similarity
        self.expand_types = list(expand_types)
        self.max_hops = max_hops
        self.search_budget = search_budget
        self.context_weight = context_weight
        self.include = set(include)
        self.exclude = set(exclude)
        self.project = project
        self.scope_weights = scope_weights

    def _usable(self, unit: ExperienceUnit | None) -> TypeGuard[ExperienceUnit]:
        if unit is None or unit.id in self.exclude:
            return False
        return unit.status == "admitted" or unit.id in self.include

    def retrieve(self, query: Query) -> list[Candidate]:
        focus = query.focus_text()
        foci = [focus, *query.points] if focus else list(query.points)
        # The task is discounted only against a focus of the episode's current step; decision
        # points are drawn from the task itself, and an analysis that misses a situation the
        # task names must not lose the unit the task alone would find.
        task_weight = self.context_weight if focus else 1.0
        texts = [*((text, 1.0) for text in foci), (query.task, task_weight)]
        texts = [(text, weight) for text, weight in texts if text.strip() and weight > 0]
        if texts and self.embedder is not None:
            vectors: list[list[float] | None] = [
                *embed(self.embedder, [text for text, _ in texts])
            ]
        else:
            vectors = [None] * len(texts)
        fused: dict[str, float] = {}
        best_focus: dict[str, float] = {}
        similarity: dict[str, float] = {}
        # In a project, matches ranked past the pool are still read: the project's own units
        # may rank there, behind other projects' units that scope weighting moves down.
        limit = self.pool_size * 2 if self.project is None else max(
            self.pool_size * 2, self.search_budget
        )
        for (text, weight), vector in zip(texts, vectors, strict=True):
            lexical = self.store.search_lexical(text, limit=limit)
            similar = (
                []
                if vector is None
                else [
                    hit
                    for hit in self.store.search_vectors(vector, limit=limit)
                    if hit[1] >= self.min_similarity
                ]
            )
            for unit_id, value in similar:
                similarity[unit_id] = max(similarity.get(unit_id, 0.0), value)
            this: dict[str, float] = {}
            for ranking in (lexical, similar):
                for rank, (unit_id, _) in enumerate(ranking):
                    this[unit_id] = this.get(unit_id, 0.0) + weight / (RRF_K + rank + 1)
            if query.points and text != query.task:
                # Decision points: a unit counts by the point it matches best. Summed, a
                # unit that touches several points weakly outranks the one that answers a
                # point, and the delivery budget then drops that point's experience.
                for unit_id, value in this.items():
                    best_focus[unit_id] = max(best_focus.get(unit_id, 0.0), value)
            else:
                for unit_id, value in this.items():
                    fused[unit_id] = fused.get(unit_id, 0.0) + value
        for unit_id, value in best_focus.items():
            fused[unit_id] = fused.get(unit_id, 0.0) + value

        words = [set(content_words(text)) for text, _ in texts]
        pool: list[Candidate] = []
        inspected = 0
        for unit_id, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            full = len(pool) >= self.pool_size
            if inspected >= self.search_budget or (full and self.project is None):
                break
            inspected += 1
            unit = self.store.get_unit(unit_id)
            if not self._usable(unit):
                continue
            if full and unit.project != self.project:
                continue  # past a full pool, only the project's own units can still enter
            weighted = score * scope_weight(unit, self.project, self.scope_weights)
            relevance = max(similarity.get(unit_id, 0.0), self._coverage(unit_id, words))
            pool.append(
                Candidate(
                    unit=unit,
                    score=weighted,
                    relevance=relevance,
                    raw_score=score,
                    _retriever_score=weighted,
                )
            )
        pool.sort(key=lambda c: c.score, reverse=True)
        return self._expand(pool[: self.pool_size], inspected)

    def _coverage(self, unit_id: str, requests: list[set[str]]) -> float:
        keyed = {w for key in self.store.keys(unit_id) for w in content_words(key.text)}
        return max((len(words & keyed) / len(words) for words in requests if words), default=0.0)

    def _expand(self, pool: list[Candidate], inspected: int) -> list[Candidate]:
        if not self.expand_types or not pool:
            return pool
        seen = {c.unit.id for c in pool}
        frontier = list(pool)
        for _ in range(self.max_hops):
            next_frontier: list[Candidate] = []
            for parent in frontier:
                types = self._neighbors(parent.unit.id)
                for dst in types:
                    if dst in seen or inspected >= self.search_budget:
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
