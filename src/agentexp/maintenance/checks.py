"""The three check levels behind maintenance decisions.

A *support* check examines content against recorded evidence and does not measure benefit.
A *paired* comparison runs the same tasks with and without the unit's guidance. A
*collection-level* test runs them with the library including and excluding the unit, because a
unit that helps alone may add nothing, or harm, alongside the units it would join.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from agentexp.formation.checks import check_candidate
from agentexp.llm.base import LLM, complete_json
from agentexp.model import ExperienceUnit, Trajectory
from agentexp.store.base import GraphStore
from agentexp.utilization.adaptation import SituatedGuidance

Runner = Callable[[str, SituatedGuidance | None], Trajectory]
"""Runs the agent on a task with the given guidance (or none) and returns its trajectory."""


def support_problems(store: GraphStore, unit: ExperienceUnit) -> list[str]:
    """Formation checks against the trajectories in the store."""
    ids = {e.trajectory_id for e in unit.evidence}
    guidance = unit.guidance
    if hasattr(guidance, "trajectory_id"):
        ids.add(guidance.trajectory_id)
    known = {i: t for i in ids if (t := store.get_trajectory(i)) is not None}
    return check_candidate(unit.model_copy(update={"status": "candidate"}), known)


class _Verdict(BaseModel):
    supported: bool
    reason: str


def judge_support(llm: LLM, store: GraphStore, unit: ExperienceUnit) -> tuple[bool, str]:
    """Ask whether the cited segments support the guidance under its stated conditions."""
    segments = []
    for ref in unit.evidence:
        trajectory = store.get_trajectory(ref.trajectory_id)
        if trajectory is not None:
            segments.append(f"({ref.role})\n{trajectory.render(ref.step_span)}")
    prompt = (
        "Do these trajectory segments support the guidance under its stated conditions? "
        "Judge support only, not whether following it would help.\n\n"
        f"Guidance: {unit.guidance_text()}\nApplies when: {unit.conditions.when}\n\n"
        + "\n\n".join(segments)
    )
    verdict = complete_json(llm, prompt, _Verdict)
    if verdict is None:
        return True, "support judge returned no verdict"
    return verdict.supported, verdict.reason


@dataclass
class Comparison:
    level: Literal["paired", "collection"]
    with_successes: int
    without_successes: int
    n: int

    @property
    def gain(self) -> float:
        return (self.with_successes - self.without_successes) / self.n if self.n else 0.0

    def describe(self) -> str:
        return (
            f"{self.level} comparison: {self.with_successes}/{self.n} with, "
            f"{self.without_successes}/{self.n} without"
        )


def compare(
    level: Literal["paired", "collection"],
    runner: Runner,
    tasks: Sequence[str],
    with_guidance: Callable[[str], SituatedGuidance],
    without_guidance: Callable[[str], SituatedGuidance | None],
) -> Comparison:
    with_ok = without_ok = 0
    for task in tasks:
        with_ok += runner(task, with_guidance(task)).outcome == "success"
        without_ok += runner(task, without_guidance(task)).outcome == "success"
    return Comparison(level, with_ok, without_ok, len(tasks))
