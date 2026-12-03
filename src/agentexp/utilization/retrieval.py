"""Experience retrieval: build a candidate pool. A high rank reflects only the matcher;
selection decides what, if anything, is supplied."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, RelationType
from agentexp.store.base import GraphStore
from agentexp.utilization.context import Query

RRF_K = 60


@dataclass
class Candidate:
    unit: ExperienceUnit
    score: float
    source: str = "match"


class Retriever:
    """Hybrid lexical (FTS5/BM25) and vector matching over index keys, fused by reciprocal
    rank, then expanded along typed relations. With no embedder the match is lexical alone.
    Expansion reaches, for example, the correction linked to a matched failure even when the
    correction's own description does not resemble the request. ``search_budget`` caps how
    many units are inspected; the delivery budget is the selector's.

    When the query has a focus (subgoal, symptoms, a request for help), the focus decides and
    the task counts at ``context_weight``: the task is the same for every consultation of an
    episode, and at full weight it would hand every step the same units. Without a focus the
    task counts in full."""

    def __init__(
        self,
        store: GraphStore,
        embedder: Embedder | None,
        *,
        pool_size: int = 20,
        min_similarity: float = 0.3,
        expand_types: Sequence[RelationType] = ("fixed_by", "requires", "implemented_by"),
        max_hops: int = 1,
        search_budget: int = 40,
        context_weight: float = 0.5,
        include: Iterable[str] = (),
        exclude: Iterable[str] = (),
    ) -> None:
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

    def _usable(self, unit: ExperienceUnit | None) -> bool:
        if unit is None or unit.id in self.exclude:
            return False
        return unit.status == "admitted" or unit.id in self.include

    def retrieve(self, query: Query) -> list[Candidate]:
        focus = query.focus_text()
        texts = [(focus, 1.0), (query.task, self.context_weight)] if focus else [(query.task, 1.0)]
        texts = [(text, weight) for text, weight in texts if text.strip() and weight > 0]
        if texts and self.embedder is not None:
            vectors: list[list[float] | None] = embed(self.embedder, [text for text, _ in texts])
        else:
            vectors = [None] * len(texts)
        fused: dict[str, float] = {}
        for (text, weight), vector in zip(texts, vectors, strict=True):
            lexical = self.store.search_lexical(text, limit=self.pool_size * 2)
            similar = (
                []
                if vector is None
                else [
                    hit
                    for hit in self.store.search_vectors(vector, limit=self.pool_size * 2)
                    if hit[1] >= self.min_similarity
                ]
            )
            for ranking in (lexical, similar):
                for rank, (unit_id, _) in enumerate(ranking):
                    fused[unit_id] = fused.get(unit_id, 0.0) + weight / (RRF_K + rank + 1)

        pool: list[Candidate] = []
        inspected = 0
        for unit_id, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
            if len(pool) >= self.pool_size or inspected >= self.search_budget:
                break
            inspected += 1
            unit = self.store.get_unit(unit_id)
            if self._usable(unit):
                pool.append(Candidate(unit=unit, score=score))
        return self._expand(pool, inspected)

    def _expand(self, pool: list[Candidate], inspected: int) -> list[Candidate]:
        if not self.expand_types or not pool:
            return pool
        seen = {c.unit.id for c in pool}
        frontier = list(pool)
        for _ in range(self.max_hops):
            next_frontier: list[Candidate] = []
            for parent in frontier:
                for rel in self.store.relations(parent.unit.id, types=self.expand_types):
                    if rel.dst in seen or inspected >= self.search_budget:
                        continue
                    inspected += 1
                    seen.add(rel.dst)
                    unit = self.store.get_unit(rel.dst)
                    if self._usable(unit):
                        child = Candidate(
                            unit=unit,
                            score=parent.score * 0.8,
                            source=f"via {rel.type} from {parent.unit.id}",
                        )
                        pool.append(child)
                        next_frontier.append(child)
            frontier = next_frontier
        return pool
