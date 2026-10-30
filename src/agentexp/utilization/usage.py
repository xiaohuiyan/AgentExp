"""Usage statistics. Utility, unlike reliability, depends on the executor and task, so it is
estimated from usage events rather than stored on the unit."""

from __future__ import annotations

from dataclasses import dataclass

from agentexp.store.base import GraphStore


@dataclass(frozen=True)
class UtilityEstimate:
    """Beta(alpha, beta) over episodes in which the unit was applied: success vs failure."""

    alpha: float = 1.0
    beta: float = 1.0

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def observations(self) -> float:
        return self.alpha + self.beta - 2.0


def utility(
    store: GraphStore,
    unit_id: str,
    *,
    executor: str | None = None,
    task_family: str | None = None,
) -> UtilityEstimate:
    """Only applied units with a known outcome count: retrieval or supply alone is not use."""
    successes = failures = 0
    for event in store.usage_for(unit_id):
        if event.applied is None or unit_id not in event.applied:
            continue
        if executor is not None and event.executor != executor:
            continue
        if task_family is not None and event.task_family != task_family:
            continue
        if event.outcome == "success":
            successes += 1
        elif event.outcome == "failure":
            failures += 1
    return UtilityEstimate(alpha=1.0 + successes, beta=1.0 + failures)


def usage_counts(store: GraphStore, unit_id: str) -> dict[str, int]:
    counts = {"retrieved": 0, "selected": 0, "supplied": 0, "applied": 0}
    for event in store.usage_for(unit_id):
        counts["retrieved"] += unit_id in event.retrieved
        counts["selected"] += unit_id in event.selected
        counts["supplied"] += unit_id in event.supplied
        counts["applied"] += unit_id in (event.applied or [])
    return counts
