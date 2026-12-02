"""Usage statistics. Utility, unlike reliability, depends on the executor and task, so it is
estimated from usage events rather than stored on the unit.

Two estimates are kept apart. ``utility()`` is the success rate of episodes in which the unit
was applied; it ranks candidates but cannot say whether the unit was needed, because it
mixes the unit's contribution with how hard its tasks were. ``utility_gain()`` compares
those episodes with episodes of the same task family in which the unit was not applied, and
is what maintenance uses to decide that a unit no longer pays off. Both are observational:
the agent chose what to apply, so a paired comparison through a runner remains the stronger
evidence."""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass, field

from agentexp.model import UsageEvent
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


@dataclass(frozen=True)
class StratumGain:
    task_family: str | None
    applied: int
    applied_successes: int
    baseline: int
    baseline_successes: int


@dataclass(frozen=True)
class UtilityGain:
    """Success rate with the unit applied minus the rate without it, within task families.

    Each family's rates are Beta(1, 1) posterior means; families are weighted by the number of
    episodes that applied the unit. Families with no baseline episode cannot be compared and
    are left out, so ``applied`` counts only compared episodes. ``gain`` is ``None`` when no
    family can be compared."""

    gain: float | None = None
    stderr: float = math.inf
    applied: int = 0
    baseline: int = 0
    strata: list[StratumGain] = field(default_factory=list)

    def bounds(self, z: float) -> tuple[float, float]:
        if self.gain is None:
            return -math.inf, math.inf
        return self.gain - z * self.stderr, self.gain + z * self.stderr

    def describe(self) -> str:
        if self.gain is None:
            return "no comparable episodes without the unit"
        return (
            f"gain {self.gain:+.2f} ± {self.stderr:.2f} over {self.applied} applied and "
            f"{self.baseline} baseline episodes"
        )


def _episodes(
    events: Iterable[UsageEvent],
    executor: str | None,
    task_family: str | None = None,
    role: str | None = None,
) -> dict[str, tuple[str | None, str, set[str]]]:
    """One record per episode: (task family, outcome, units applied in any consultation).

    Several consultations of one episode share its outcome; counting each would weigh a
    long episode as many. Events without an episode id stand for themselves. Only success
    and failure count."""
    episodes: dict[str, tuple[str | None, str, set[str]]] = {}
    for event in events:
        if event.outcome not in ("success", "failure"):
            continue
        if executor is not None and event.executor != executor:
            continue
        if task_family is not None and event.task_family != task_family:
            continue
        if role is not None and event.role != role:
            continue
        key = event.episode_id or event.id
        family, outcome, applied = episodes.get(key, (event.task_family, event.outcome, set()))
        applied |= set(event.applied or [])
        episodes[key] = (family or event.task_family, outcome, applied)
    return episodes


def utility(
    store: GraphStore,
    unit_id: str,
    *,
    executor: str | None = None,
    task_family: str | None = None,
    role: str | None = None,
) -> UtilityEstimate:
    """Only applied units with a known outcome count: retrieval or supply alone is not use."""
    successes = failures = 0
    episodes = _episodes(store.usage_for(unit_id), executor, task_family, role)
    for _, outcome, applied in episodes.values():
        if unit_id not in applied:
            continue
        if outcome == "success":
            successes += 1
        else:
            failures += 1
    return UtilityEstimate(alpha=1.0 + successes, beta=1.0 + failures)


def utility_gain(
    store: GraphStore,
    unit_id: str,
    *,
    executor: str | None = None,
    role: str | None = None,
    events: Iterable[UsageEvent] | None = None,
) -> UtilityGain:
    """Compare episodes that applied the unit with episodes of the same task family that did
    not. Stratifying by family keeps a unit that is used only on hard tasks from looking
    harmful, and one used only on easy tasks from looking useful. ``executor`` and ``role``
    restrict both sides to one recipient. Pass ``events`` to reuse one read of the usage log
    across units."""
    counts: dict[str | None, list[int]] = {}  # family -> [n_with, s_with, n_without, s_without]
    events = store.list_usage() if events is None else events
    for family, outcome, applied in _episodes(events, executor, role=role).values():
        c = counts.setdefault(family, [0, 0, 0, 0])
        offset = 0 if unit_id in applied else 2
        c[offset] += 1
        c[offset + 1] += outcome == "success"

    strata = [
        StratumGain(family, n_w, s_w, n_o, s_o)
        for family, (n_w, s_w, n_o, s_o) in counts.items()
        if n_w and n_o
    ]
    if not strata:
        return UtilityGain()

    total = sum(s.applied for s in strata)
    gain = variance = 0.0
    for s in strata:
        weight = s.applied / total
        p_w, v_w = _beta(s.applied_successes, s.applied)
        p_o, v_o = _beta(s.baseline_successes, s.baseline)
        gain += weight * (p_w - p_o)
        variance += weight**2 * (v_w + v_o)
    return UtilityGain(
        gain=gain,
        stderr=math.sqrt(variance),
        applied=total,
        baseline=sum(s.baseline for s in strata),
        strata=strata,
    )


def _beta(successes: int, n: int) -> tuple[float, float]:
    """Mean and variance of the Beta(1 + successes, 1 + failures) posterior."""
    a, b = 1.0 + successes, 1.0 + n - successes
    return a / (a + b), a * b / ((a + b) ** 2 * (a + b + 1))


def usage_counts(store: GraphStore, unit_id: str) -> dict[str, int]:
    counts = {"retrieved": 0, "selected": 0, "supplied": 0, "applied": 0}
    for event in store.usage_for(unit_id):
        counts["retrieved"] += unit_id in event.retrieved
        counts["selected"] += unit_id in event.selected
        counts["supplied"] += unit_id in event.supplied
        counts["applied"] += unit_id in (event.applied or [])
    return counts

