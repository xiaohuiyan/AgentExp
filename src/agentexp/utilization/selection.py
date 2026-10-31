"""Experience selection: check fit, weigh expected benefit, and fix the supplied set, which may
be empty. Similarity alone is a poor guide: a similar unit may assume unavailable tools or
permissions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

from agentexp.model import Condition, ExperienceUnit
from agentexp.store.base import GraphStore
from agentexp.utilization.context import Context, Query
from agentexp.utilization.retrieval import Candidate
from agentexp.utilization.usage import utility

if TYPE_CHECKING:
    from agentexp.utilization.judge import Judge

ConditionStatus = Literal["supported", "contradicted", "unresolved"]


class ConditionCheck(BaseModel):
    condition: Condition
    status: ConditionStatus
    reason: str = ""


class ApplicabilityChecker:
    """Checks keyed conditions against the Context. Unkeyed or unknown conditions stay
    unresolved and travel on as open checks."""

    def check(self, unit: ExperienceUnit, context: Context) -> list[ConditionCheck]:
        return [self._check(c, context) for c in unit.conditions.items]

    def _check(self, condition: Condition, context: Context) -> ConditionCheck:
        kind, _, value = (condition.key or "").partition(":")
        status: ConditionStatus = "unresolved"
        if kind == "tool" and context.tools is not None:
            status = "supported" if value in context.tools else "contradicted"
        elif kind == "permission" and context.permissions is not None:
            status = "supported" if value in context.permissions else "contradicted"
        elif kind == "fact":
            name, _, expected = value.partition("=")
            if name in context.facts:
                actual = context.facts[name]
                holds = str(actual) == expected if expected else bool(actual)
                status = "supported" if holds else "contradicted"
        elif kind == "executor" and context.executor is not None:
            status = "supported" if value.lower() in context.executor.lower() else "contradicted"
        return ConditionCheck(condition=condition, status=status)


class JudgeError(RuntimeError):
    """The judge's answer could not be used; selection then supplies nothing."""


class Selected(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    unit: ExperienceUnit
    score: float
    source: str
    checks: list[ConditionCheck]
    open_checks: list[str]
    unmet: list[str] = []
    """Non-essential conditions that do not hold here."""
    utility: float
    adapted: str | None = None
    """The judge's restatement for the current request; the unit itself is unchanged."""
    reminder: str | None = None


class Selection(BaseModel):
    decision: Literal["use", "renew_search", "none"]
    items: list[Selected] = []
    retrieved: list[str] = []
    excluded: list[tuple[str, str]] = []
    conflicts: list[tuple[str, str]] = []
    reason: str = ""


class Selector:
    """Filters by applicability, ranks by relevance, reliability, and per-executor utility,
    then builds the set: drops near-duplicates, flags conflicts, adds required units, and
    stops at the delivery budget.

    With a ``judge``, that set is a candidate pool (size it with ``max_units``): one model
    call keeps the candidates whose conditions hold for the request and restates them, and a
    failed call supplies nothing."""

    def __init__(
        self,
        store: GraphStore,
        *,
        checker: ApplicabilityChecker | None = None,
        max_units: int = 5,
        max_chars: int = 4000,
        weights: tuple[float, float, float] = (0.6, 0.2, 0.2),
        add_required: bool = True,
        judge: Judge | None = None,
    ) -> None:
        self.store = store
        self.checker = checker or ApplicabilityChecker()
        self.max_units = max_units
        self.max_chars = max_chars
        self.weights = weights
        self.add_required = add_required
        self.judge = judge

    def select(
        self, candidates: Sequence[Candidate], context: Context, query: Query | None = None
    ) -> Selection:
        """``query`` is the request the judge checks fit against; without a judge only the
        keyed conditions in ``context`` are checked."""
        retrieved = [c.unit.id for c in candidates]
        if not candidates:
            return Selection(decision="none", reason="no candidates retrieved")
        excluded: list[tuple[str, str]] = []
        viable: list[Selected] = []
        top = max(c.score for c in candidates) or 1.0
        w_rel, w_reliability, w_utility = self.weights
        for c in candidates:
            item = self._assess(c, context, top, w_rel, w_reliability, w_utility)
            if isinstance(item, str):
                excluded.append((c.unit.id, item))
            else:
                viable.append(item)
        viable.sort(key=lambda s: s.score, reverse=True)

        chosen: list[Selected] = []
        conflicts: list[tuple[str, str]] = []
        chars = 0
        by_id = {s.unit.id: s for s in viable}
        queue = list(viable)
        while queue and len(chosen) < self.max_units:
            item = queue.pop(0)
            if any(s.unit.id == item.unit.id for s in chosen):
                continue
            chosen_ids = {s.unit.id for s in chosen}
            near = self._related(item.unit.id, chosen_ids, ("similar_to", "merged_into"))
            if near:
                excluded.append((item.unit.id, f"near-duplicate of {near}"))
                continue
            clash = self._related(item.unit.id, chosen_ids, ("conflicts_with",))
            if clash:
                conflicts.append((item.unit.id, clash))
                excluded.append((item.unit.id, f"conflicts with {clash}"))
                continue
            size = len(item.unit.guidance_text())
            if chosen and chars + size > self.max_chars:
                excluded.append((item.unit.id, "over the delivery budget"))
                continue
            chosen.append(item)
            chars += size
            if self.add_required:
                queue[:0] = self._required(item, by_id, context, excluded)

        if not chosen:
            return Selection(
                decision="renew_search",
                retrieved=retrieved,
                excluded=excluded,
                conflicts=conflicts,
                reason="every candidate was excluded",
            )
        selection = Selection(
            decision="use",
            items=chosen,
            retrieved=retrieved,
            excluded=excluded,
            conflicts=conflicts,
        )
        if self.judge is None:
            return selection
        return self._judged(selection, query or Query(task=""), context)

    def _judged(self, selection: Selection, query: Query, context: Context) -> Selection:
        pool = [s for s in selection.items if not s.source.startswith("required by ")]
        try:
            kept = self.judge.choose(pool, query, context)
        except JudgeError as exc:
            return selection.model_copy(
                update={
                    "decision": "none",
                    "items": [],
                    "excluded": selection.excluded
                    + [(s.unit.id, "judge failed") for s in selection.items],
                    "reason": str(exc),
                }
            )
        # A kept unit brings the units it requires, as stored.
        kept_ids = {s.unit.id for s in kept}
        items: list[Selected] = []
        for item in kept:
            items.append(item)
            for dep in selection.items:
                if dep.source == f"required by {item.unit.id}" and dep.unit.id not in kept_ids:
                    items.append(dep)
                    kept_ids.add(dep.unit.id)
        dropped = [
            (s.unit.id, "not chosen by the judge")
            for s in selection.items
            if s.unit.id not in kept_ids
        ]
        return selection.model_copy(
            update={
                "decision": "use" if items else "none",
                "items": items,
                "excluded": selection.excluded + dropped,
                "reason": "" if items else "the judge found no candidate that fits",
            }
        )

    def _assess(
        self,
        c: Candidate,
        context: Context,
        top: float,
        w_rel: float,
        w_reliability: float,
        w_utility: float,
    ) -> Selected | str:
        checks = self.checker.check(c.unit, context)
        for check in checks:
            if check.status == "contradicted" and check.condition.essential:
                return f"contradicted: {check.condition.statement}"
        open_checks = [ch.condition.statement for ch in checks if ch.status == "unresolved"]
        unmet = [ch.condition.statement for ch in checks if ch.status == "contradicted"]
        u = utility(self.store, c.unit.id, executor=context.executor).mean
        score = w_rel * (c.score / top) + w_reliability * c.unit.reliability.mean + w_utility * u
        return Selected(
            unit=c.unit,
            score=score,
            source=c.source,
            checks=checks,
            open_checks=open_checks,
            unmet=unmet,
            utility=u,
        )

    def _related(self, unit_id: str, others: set[str], types: tuple[str, ...]) -> str | None:
        for rel in self.store.relations(unit_id, types=list(types), direction="both"):
            other = rel.dst if rel.src == unit_id else rel.src
            if other in others:
                return other
        return None

    def _required(
        self,
        item: Selected,
        by_id: dict[str, Selected],
        context: Context,
        excluded: list[tuple[str, str]],
    ) -> list[Selected]:
        required = []
        for rel in self.store.relations(item.unit.id, types=["requires"]):
            dep = by_id.get(rel.dst)
            if dep is None:
                unit = self.store.get_unit(rel.dst)
                if unit is None or unit.status != "admitted":
                    continue
                assessed = self._assess(
                    Candidate(unit=unit, score=item.score), context, 1.0, *self.weights
                )
                if isinstance(assessed, str):
                    excluded.append((unit.id, assessed))
                    continue
                dep = assessed
            required.append(dep.model_copy(update={"source": f"required by {item.unit.id}"}))
        return required
