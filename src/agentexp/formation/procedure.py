"""Procedural-level experience: turn a successful trajectory into reusable steps."""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    ConditionOut,
    FormationContext,
    FormationResult,
)
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Procedure,
    Reliability,
    StepSpan,
    Trajectory,
)

Verifier = Callable[[ExperienceUnit], Trajectory]
"""Replays a candidate procedure and returns the resulting trajectory."""


class _ProcedureOut(BaseModel):
    name: str
    description: str
    steps: list[str]
    params: dict[str, str] = {}
    preconditions: list[str] = []
    termination: str | None = None
    when: str
    conditions: list[ConditionOut] = []
    evidence_span: StepSpan


_PROMPT = """Turn this successful trajectory into a reusable procedure for comparable tasks.

{trajectory}

Keep only the steps that the outcome depended on. Replace task-specific values with named
parameters written as {{param}} and describe each parameter. State preconditions, when to stop,
and the conditions under which the procedure applies. evidence_span is the [start, end] step
range (0-based, inclusive) that the procedure is drawn from.

{key_help}"""


class ProcedureFormer:
    """Without an LLM, keeps the trajectory's actions in order as steps. With an LLM, extracts a
    parameterized workflow (AWM-style). An optional ``verifier`` replays the candidate; a failed
    replay rejects it, and the replay trajectory becomes evidence either way."""

    name = "procedure"

    def __init__(self, llm: LLM | None = None, verifier: Verifier | None = None) -> None:
        self.llm = llm
        self.verifier = verifier

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        if trajectory.outcome != "success" or not trajectory.steps:
            return FormationResult()
        unit = self._from_llm(trajectory) if self.llm else None
        unit = unit or self._heuristic(trajectory)
        result = FormationResult(units=[unit])
        if self.verifier is not None:
            replay = self.verifier(unit)
            ok = replay.outcome == "success"
            unit.evidence.append(
                EvidenceRef(trajectory_id=replay.id, role="supports" if ok else "contradicts")
            )
            unit.reliability = unit.reliability.observe(supports=ok)
            result.trajectories.append(replay)
            if not ok:
                result.units, result.rejected = [], [(unit, "verification replay failed")]
        return result

    def _heuristic(self, trajectory: Trajectory) -> ExperienceUnit:
        steps: list[str] = []
        for step in trajectory.steps:
            if step.action and (not steps or steps[-1] != step.action):
                steps.append(step.action)
        span = (0, len(trajectory.steps) - 1)
        return ExperienceUnit(
            guidance=Procedure(
                name=_slug(trajectory.task),
                description=f"Steps that completed: {trajectory.task}",
                steps=steps,
                termination=trajectory.output,
            ),
            conditions=Conditions(
                when=f"Tasks like: {trajectory.task}",
                items=[
                    Condition(kind="tool", statement=f"the {t} tool is available", key=f"tool:{t}")
                    for t in trajectory.executor.tools
                ],
            ),
            evidence=[EvidenceRef(trajectory_id=trajectory.id, step_span=span)],
            reliability=Reliability(label_source=trajectory.label_source()),
            types=["success"],
            application="procedure_reuse",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )

    def _from_llm(self, trajectory: Trajectory) -> ExperienceUnit | None:
        prompt = _PROMPT.format(trajectory=trajectory.render(), key_help=CONDITION_KEY_HELP)
        out = complete_json(self.llm, prompt, _ProcedureOut)
        if out is None:
            return None
        return ExperienceUnit(
            guidance=Procedure(
                name=out.name,
                description=out.description,
                steps=out.steps,
                params=out.params,
                preconditions=out.preconditions,
                termination=out.termination,
            ),
            conditions=Conditions(when=out.when, items=[c.to_condition() for c in out.conditions]),
            evidence=[
                EvidenceRef(trajectory_id=trajectory.id, step_span=out.evidence_span, derived=True)
            ],
            reliability=Reliability(label_source=trajectory.label_source()),
            types=["success"],
            application="procedure_reuse",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )


def _slug(text: str, words: int = 6) -> str:
    return "_".join(re.findall(r"[a-z0-9]+", text.lower())[:words]) or "procedure"
