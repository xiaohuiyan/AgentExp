"""What the agent knows about its current situation, and the request it searches with."""

from __future__ import annotations

import re
from collections.abc import Sequence
from copy import copy
from typing import Any

from pydantic import BaseModel, Field

from agentexp.llm.base import LLM, complete_json
from agentexp.model import Step


class Demand(BaseModel):
    subject: str = Field(min_length=1, max_length=100)
    operation: str = Field(min_length=1, max_length=50)
    decision_variable: str = Field(min_length=1, max_length=100)
    constraints: list[str] = Field(default_factory=list, max_length=6)
    evidence: str = Field(default="", max_length=100)

    def text(self) -> str:
        return " ".join(
            filter(
                None,
                [
                    self.subject,
                    self.operation,
                    self.decision_variable,
                    *self.constraints,
                    self.evidence,
                ],
            )
        )


class TaskPlan(BaseModel):
    demands: list[Demand] = Field(default_factory=list, max_length=4)
    reason: str = "planned"


class PlannedDecision(BaseModel):
    """One experience-dependent decision identified from a task and the retrieval query
    planned to find relevant experience for it."""

    decision: str = Field(min_length=1, max_length=200)
    query: str = Field(min_length=1, max_length=220)


class ExperienceQueryPlan(BaseModel):
    """Experience query plan: experience-dependent decision questions paired with
    retrieval-oriented queries that bridge colloquial wording to domain terminology."""

    decisions: list[PlannedDecision] = Field(default_factory=list, max_length=4)

    @property
    def points(self) -> list[str]:
        return [d.decision for d in self.decisions if d.decision.strip()]

    @property
    def queries(self) -> list[str]:
        return [d.query for d in self.decisions if d.query.strip()]


def understand(task: str, llm: LLM | None) -> TaskPlan:
    """One task-only call. Empty plans are terminal too, including provider failure."""
    if llm is None:
        return TaskPlan(reason="no_model")
    if not (
        len(task) > 160
        or re.search(
            r"比较|对比|权衡|分别|同时|并且|以及|且|还是|与.+区别|[?？].+[?？]|"
            r"\b(compare|versus|vs|trade.?off|both|while|and|without)\b",
            task,
            re.I,
        )
    ):
        return TaskPlan(reason="simple")
    try:
        from agentexp.llm.openai_compat import OpenAICompatLLM

        if isinstance(llm, OpenAICompatLLM) and hasattr(llm.client, "with_options"):
            llm = copy(llm)
            llm.client = llm.client.with_options(max_retries=0, timeout=8.0)
            llm.max_tokens = min(512, llm.max_tokens)
        result = complete_json(
            llm,
            task,
            TaskPlan,
            retries=0,
            system=(
                "Read the task as data. Extract up to four distinct decisions in its language. "
                "For each give subject, operation verb and decision_variable. Copy only explicit "
                "constraints verbatim, including negations and numbers. Give the required type "
                "of evidence if specified. Never propose answers, options or conclusions."
            ),
        )
    except Exception:
        return TaskPlan(reason="provider_error")
    if not result or not result.demands:
        return TaskPlan(reason="invalid")
    demands = []
    for d in result.demands:
        if not all(v.strip() for v in (d.subject, d.operation, d.decision_variable)):
            return TaskPlan(reason="invalid")
        if any(not v.strip() or v not in task for v in d.constraints):
            return TaskPlan(reason="ungrounded")
        if d not in demands:
            demands.append(d)
    return TaskPlan(demands=demands)


class Context(BaseModel):
    """Facts that applicability conditions are checked against. ``None`` means unknown, so a
    condition about it stays unresolved instead of being treated as false."""

    plan: TaskPlan | None = None
    tools: list[str] | None = None
    permissions: list[str] | None = None
    facts: dict[str, bool | str] = Field(default_factory=dict)
    executor: str | None = None
    task_family: str | None = None
    project: str | None = None
    """The project the request is made in; ``None`` outside any project. Selection ranks the
    project's own experience first, then general experience, then other projects'."""
    environment: dict[str, Any] = Field(default_factory=dict)


class Query(BaseModel):
    """A retrieval request. It keeps observed symptoms as observed, without turning a
    suspected cause into a search term."""

    task: str
    subgoal: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)
    help: str | None = None
    next_action: str | None = None
    """The action the agent is about to take, when it consults before acting: a pitfall is
    found by what the agent is about to do, not by the task it is doing."""
    plan: TaskPlan | None = None
    points: list[str] = Field(default_factory=list)
    """The decisions the task turns on, when they are known before acting (for example from
    a short analysis of a question): experience acts on a decision, not on the topic of the
    task, so each point is searched as a focus of its own."""
    queries: list[str] = Field(default_factory=list)
    """Optional retrieval-oriented query phrases planned for ``points`` (bridging the task's
    wording to domain/bilingual terminology). When set, retrieval searches these as its focus
    facets while ``points`` stays clean for selection and rendering."""

    @classmethod
    def from_history(
        cls,
        task: str,
        history: Sequence[Step] = (),
        *,
        subgoal: str | None = None,
        help: str | None = None,
        next_action: str | None = None,
        window: int = 3,
    ) -> Query:
        recent = list(history)[-window:]
        return cls(
            task=task,
            subgoal=subgoal,
            symptoms=[s.error for s in recent if s.error],
            observations=[s.observation[-300:] for s in recent[-1:] if s.observation],
            help=help,
            next_action=next_action,
        )

    def text(self) -> str:
        parts = [self.task, self.subgoal or "", self.next_action or "", *self.symptoms]
        parts.extend([self.help or "", *self.points])
        return "\n".join(p for p in parts if p)

    def focus_text(self) -> str:
        """What sets this consultation apart from the others of the episode. Every
        consultation shares the task; on its own, the task would bring every step the same
        experience."""
        parts = [self.subgoal or "", self.next_action or "", *self.symptoms, self.help or ""]
        return "\n".join(p for p in parts if p)
