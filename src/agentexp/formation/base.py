"""Formation proposes candidate experience from trajectories; it never admits anything."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from pydantic import BaseModel

from agentexp.model import (
    Condition,
    ConditionKind,
    ExperienceType,
    ExperienceUnit,
    Relation,
    Trajectory,
)


@dataclass
class FormationContext:
    """What a former may consult besides the new trajectory: earlier trajectories (H_<k) and
    experience already retained (R_k)."""

    history: Sequence[Trajectory] = ()
    existing: Sequence[ExperienceUnit] = ()


@dataclass
class FormationResult:
    units: list[ExperienceUnit] = field(default_factory=list)
    relations: list[Relation] = field(default_factory=list)
    trajectories: list[Trajectory] = field(default_factory=list)
    rejected: list[tuple[ExperienceUnit, str]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def extend(self, other: FormationResult) -> None:
        self.units += other.units
        self.relations += other.relations
        self.trajectories += other.trajectories
        self.rejected += other.rejected
        self.errors += other.errors


class Former(Protocol):
    name: str

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult: ...


# --- shared pieces ----------------------------------------------------------------------------

CONDITION_KEY_HELP = (
    "Give a checkable condition a key: tool:<name>, permission:<name> "
    "(for example permission:write_env or permission:network), fact:<name>, or "
    "executor:<model>. Mark a condition essential only if the guidance is wrong or unsafe "
    "without it."
)


class ConditionOut(BaseModel):
    kind: ConditionKind
    statement: str
    essential: bool = True
    key: str | None = None

    def to_condition(self) -> Condition:
        return Condition(**self.model_dump())


def outcome_types(trajectory: Trajectory) -> list[ExperienceType]:
    return {"success": ["success"], "failure": ["failure"]}.get(trajectory.outcome, [])


_QUOTED = re.compile(r"""(['"`])(?:(?!\1).)+\1""")
_NUMBER = re.compile(r"\b\d+\b")


def normalize_error(error: str) -> str:
    """Keep the error's kind and wording, drop the specifics that vary between occurrences."""
    return _NUMBER.sub("<n>", _QUOTED.sub("'<value>'", error)).strip()


def clip(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."
