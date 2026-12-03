"""A single-turn answer agent for the web UI: the same model answers the same task once
without experience and once with the guidance the library supplies, so the two can be shown
side by side. Every call goes through ``llm.base.complete`` inside a cost meter."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel

from agentexp.cost import meter
from agentexp.llm.base import LLM, LLMError, complete, complete_json
from agentexp.model import Cost, Executor, Feedback, Step, Trajectory

SYSTEM = (
    "You are a capable assistant. Solve the user's task directly and concretely; when the task "
    "calls for actions, give the commands or steps you would take, in order."
)
WITH_EXPERIENCE = (
    SYSTEM + "\n\n{guidance}\n\nApply that experience only where its conditions hold for this "
    "task."
)

JUDGE_PROMPT = """Decide whether an answer accomplishes a task.

Task:
{task}

{reference}Answer:
{answer}

Return JSON {{"success": true or false, "reason": "one sentence"}}."""


@dataclass
class Answer:
    output: str = ""
    seconds: float = 0.0
    cost: Cost = field(default_factory=Cost)
    error: str | None = None


class Verdict(BaseModel):
    success: bool
    reason: str = ""


class AnswerAgent:
    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    @property
    def model(self) -> str | None:
        model = getattr(self.llm, "model", None)
        return model if isinstance(model, str) else getattr(self.llm, "name", None)

    def answer(self, task: str, guidance: str | None = None) -> Answer:
        system = WITH_EXPERIENCE.format(guidance=guidance) if guidance else SYSTEM
        started = time.perf_counter()
        with meter() as metered:
            try:
                output, error = complete(self.llm, task, system=system), None
            except LLMError as exc:
                output, error = "", str(exc)
        return Answer(
            output=output,
            seconds=time.perf_counter() - started,
            cost=metered.cost,
            error=error,
        )

    def judge(self, task: str, answer: str, reference: str = "") -> tuple[Verdict | None, Cost]:
        """The model's verdict on an answer, against a reference answer or criteria if given;
        ``None`` when it gives no usable verdict."""
        ref = f"Reference answer or criteria:\n{reference}\n\n" if reference.strip() else ""
        with meter() as metered:
            try:
                verdict = complete_json(
                    self.llm,
                    JUDGE_PROMPT.format(task=task, reference=ref, answer=answer),
                    Verdict,
                )
            except LLMError:
                verdict = None
        return verdict, metered.cost

    def trajectory(
        self,
        task: str,
        answer: Answer,
        outcome: Literal["success", "failure", "unknown"],
        *,
        feedback: str = "",
        feedback_source: Literal["human", "model"] = "human",
        task_family: str | None = None,
        attempt_group: str | None = None,
        tags: list[str] | None = None,
        project: str | None = None,
    ) -> Trajectory:
        notes = []
        if feedback.strip() or outcome != "unknown":
            notes.append(
                Feedback(
                    source=feedback_source,
                    value=1.0 if outcome == "success" else 0.0 if outcome == "failure" else None,
                    text=feedback.strip(),
                )
            )
        return Trajectory(
            task=task,
            steps=[Step(action="answer", observation=answer.output, error=answer.error)],
            output=answer.output,
            outcome=outcome,
            feedback=notes,
            task_family=task_family,
            project=project,
            attempt_group=attempt_group,
            executor=Executor(model=self.model, agent="agentexp-web"),
            tags=tags or [],
        )
