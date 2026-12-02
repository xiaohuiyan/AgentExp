"""Formation proposes candidate experience from trajectories; it never admits anything."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Annotated, Any, Protocol

from pydantic import BaseModel, BeforeValidator

from agentexp.model import (
    Condition,
    ConditionKind,
    Cost,
    ExperienceType,
    ExperienceUnit,
    Relation,
    StepSpan,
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
    cost: Cost | None = None
    source: Trajectory | None = None
    """The trajectory the units were formed from, once the library has stored it."""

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
    "executor:<model>, or role:<name> when only an agent in that role should receive it "
    "(for example role:orchestrator). Mark a condition essential only if the guidance is "
    "wrong or unsafe without it."
)


REASONING_HELP = """Besides the directive itself, give each item:
- "analysis": the problem behind it, in two to four sentences: what goes wrong or what is at
  stake, why (the cause or mechanism), and how it shows up, so an agent can recognize the same
  problem in a task described differently. State it in general terms, not this case's values.
- "reasoning": the decision process, in two to four sentences: the signals to check, the
  alternatives and why they lose, the trade-off, and when the directive should not be followed.
Both must rest on the evidence given here. Where it implies a cause without stating it, say so
("presumably because ..."); do not invent facts, alternatives, or numbers it does not support.
Leave a field empty only if the evidence says nothing to it."""


def _one_span_as_list(value: Any) -> Any:
    """A model asked for a list of spans often writes the single span ``[2, 5]`` for
    ``[[2, 5]]``. That reading is unambiguous; any other shape is left to validation."""
    if isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value):
        return [value]
    return value


Spans = Annotated[list[StepSpan], BeforeValidator(_one_span_as_list)]
"""``evidence_spans`` of an LLM former's output item."""


class ReasonedOut(BaseModel):
    """The analysis and reasoning fields of an LLM former's output item."""

    analysis: str = ""
    reasoning: str = ""


class ConditionOut(BaseModel):
    kind: ConditionKind
    statement: str
    essential: bool = True
    key: str | None = None

    def to_condition(self) -> Condition:
        return Condition(**self.model_dump())


_MODIFYING = re.compile(
    r"\b(?:pip3?|uv|poetry|conda|npm|yarn|pnpm|apt(?:-get)?|brew|cargo|gem)\s+"
    r"(?:install|add|remove|uninstall|update|upgrade)\b"
    r"|^\s*(?:edit|write|create|delete|patch)\s*:"
    r"|\b(?:rm|mv|chmod|chown)\s"
    r"|\bgit\s+(?:commit|push|reset|checkout|rebase|merge)\b",
    re.IGNORECASE,
)


def modifies_environment(action: str) -> bool:
    """Whether an action changes the environment (installs, edits, deletes) rather than
    inspecting it. Heuristic: an LLM former states such permissions explicitly."""
    return bool(_MODIFYING.search(action))


def write_permission(essential: bool) -> Condition:
    return Condition(
        kind="permission",
        statement="may modify the environment",
        key="permission:write_env",
        essential=essential,
    )


def outcome_types(trajectory: Trajectory) -> list[ExperienceType]:
    return {"success": ["success"], "failure": ["failure"]}.get(trajectory.outcome, [])


_QUOTED = re.compile(r"""(['"`])(?:(?!\1).)+\1""")
_NUMBER = re.compile(r"\b\d+\b")


def normalize_error(error: str) -> str:
    """Keep the error's kind and wording, drop the specifics that vary between occurrences."""
    return _NUMBER.sub("<n>", _QUOTED.sub("'<value>'", error)).strip()


def clip(text: str, n: int = 160) -> str:
    return text if len(text) <= n else text[: n - 3] + "..."
