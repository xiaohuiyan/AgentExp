"""Maintenance policy and the plan that maintenance proposes before applying it."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from agentexp.model import CheckLevel, ExperienceUnit

Operation = Literal["admit", "defer", "reject", "absorb", "merge", "refine", "retire", "flag"]


@dataclass
class MaintenancePolicy:
    # admission
    duplicate_threshold: float = 0.92
    defer_self_labeled: bool = False
    admit_authored: bool = True
    judge_support: bool = False
    """With an LLM, ask whether the cited trajectory segments support each candidate."""
    paired_tasks: list[str] = field(default_factory=list)
    """Tasks on which a candidate is compared with and without its guidance (needs a runner)."""
    collection_tasks: list[str] = field(default_factory=list)
    """Tasks on which the library is compared with and without the candidate (needs a runner)."""
    min_gain: float = 0.0
    # refinement
    review_failures: bool = True
    protect_authored: bool = True
    """Never rewrite a human-authored unit; flag it for its authors instead."""
    # consolidation
    consolidate: bool = True
    # retirement
    retire_below: float = 0.3
    min_observations: float = 5
    min_utility: float = 0.2
    min_applied: float = 5


class MaintenanceDecision(BaseModel):
    operation: Operation
    unit_id: str
    check_level: CheckLevel = "none"
    reason: str = ""
    target_id: str | None = None
    unit: ExperienceUnit | None = None
    patch: dict[str, Any] | None = None


class MaintenancePlan(BaseModel):
    decisions: list[MaintenanceDecision] = []
    reviewed_usage: list[str] = []
    applied: bool = False

    def summary(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for d in self.decisions:
            counts[d.operation] = counts.get(d.operation, 0) + 1
        return counts
