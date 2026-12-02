"""What the agent knows about its current situation, and the request it searches with."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, Field

from agentexp.model import Step


class Context(BaseModel):
    """Facts that applicability conditions are checked against. ``None`` means unknown, so a
    condition about it stays unresolved instead of being treated as false."""

    tools: list[str] | None = None
    permissions: list[str] | None = None
    facts: dict[str, bool | str] = Field(default_factory=dict)
    executor: str | None = None
    role: str | None = None
    """The recipient's role when several agents share a repository (orchestrator, coder, ...);
    selection can allocate experience by it."""
    task_family: str | None = None
    environment: dict[str, Any] = Field(default_factory=dict)


class Query(BaseModel):
    """A retrieval request. It keeps observed symptoms as observed, without turning a
    suspected cause into a search term."""

    task: str
    subgoal: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    help: str | None = None

    @classmethod
    def from_history(
        cls,
        task: str,
        history: Sequence[Step] = (),
        *,
        subgoal: str | None = None,
        help: str | None = None,
        window: int = 3,
    ) -> Query:
        recent = list(history)[-window:]
        return cls(
            task=task,
            subgoal=subgoal,
            symptoms=[s.error for s in recent if s.error],
            observations=[s.observation[-300:] for s in recent[-1:] if s.observation],
            help=help,
        )

    def text(self) -> str:
        parts = [self.task, self.subgoal or "", *self.symptoms, self.help or ""]
        return "\n".join(p for p in parts if p)

    def focus_text(self) -> str:
        """What sets this consultation apart from the others of the episode. Every
        consultation shares the task; on its own, the task would bring every step the same
        experience."""
        parts = [self.subgoal or "", *self.symptoms, self.help or ""]
        return "\n".join(p for p in parts if p)
