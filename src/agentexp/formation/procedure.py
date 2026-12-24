"""Procedural-level experience: turn a successful trajectory into reusable steps."""

from __future__ import annotations

from collections.abc import Callable

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DECISION_GUIDE_HELP,
    DEFAULT_LANGUAGE,
    PROCEDURE_GOAL_HELP,
    TRAJECTORY_GROUNDING_HELP,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    episode_intent,
    existing_help,
    fallback_goal,
    language_help,
    modifies_environment,
    render_numbered_trajectory,
    write_permission,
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


class _ProcedureOut(ReasonedOut):
    name: str = ""
    description: str = ""
    steps: list[str] = []
    params: dict[str, str] = {}
    preconditions: list[str] = []
    termination: str | None = None
    when: str = ""
    conditions: list[ConditionOut] = []
    evidence_span: StepSpan | None = None


_SYSTEM = """Turn a successful multi-step trajectory into a reusable procedure for comparable tasks.

Keep only the steps actually executed in the trajectory that the outcome depended on — NEVER
invent extra steps, branches, or verification strategies that did not occur in the trajectory.
Replace task-specific values with named parameters written as {{param}} and describe each
parameter in general terms (never append source-case values like "(in this trajectory: foo)").
State preconditions, the concrete observable verification/stop signal in "termination", a
REQUIRED non-empty "analysis" explaining why this workflow works and what fails without it,
and the conditions (including "excludes": true boundaries where the workflow does not apply).
evidence_span is the [start, end] step range (0-based, inclusive) within the trajectory's valid
step indices covering from the first workflow step through its verification step. If the
trajectory contains no reusable multi-step workflow (or existing experience already covers it),
return {{"name": "", "steps": []}}.

{grounding_help}

{decision_guide_help} For a procedure, the analysis (REQUIRED, non-empty) says what the workflow
is for and what goes wrong without it.

{key_help}"""


class ProcedureFormer:
    """Without an LLM, keeps the trajectory's actions in order as steps. With an LLM, extracts a
    parameterized workflow (AWM-style). An optional ``verifier`` replays the candidate; a failed
    replay rejects it, and the replay trajectory becomes evidence either way."""

    name = "procedure"

    def __init__(
        self,
        llm: LLM | None = None,
        verifier: Verifier | None = None,
        *,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.llm = llm
        self.language = language
        self.verifier = verifier

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        if trajectory.outcome != "success" or not trajectory.steps:
            return FormationResult()
        # One distinct action is not a multi-step workflow (e.g. a single `ls` or `answer`).
        distinct_actions = {s.action.strip() for s in trajectory.steps if s.action.strip()}
        if len(distinct_actions) < 2:
            return FormationResult()
        if self.llm is not None:
            unit, error = self._from_llm(trajectory, context)
            if error:
                return FormationResult(errors=[error])
        else:
            unit = self._heuristic(trajectory)
        if unit is None:
            return FormationResult()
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

    def _heuristic(self, trajectory: Trajectory) -> ExperienceUnit | None:
        steps: list[str] = []
        for step in trajectory.steps:
            if step.action and (not steps or steps[-1] != step.action):
                steps.append(step.action)
        # One action is not a workflow: a single-turn answer would become "1. answer".
        if len(set(steps)) < 2:
            return None
        span = (0, len(trajectory.steps) - 1)
        zh = self.language == "zh"
        conditions = [
            Condition(
                kind="tool",
                statement=f"可以使用 {t} 工具" if zh else f"the {t} tool is available",
                key=f"tool:{t}",
            )
            for t in trajectory.executor.tools
        ]
        # Following the steps repeats their changes, so permission to make them is essential.
        if any(modifies_environment(s) for s in steps):
            conditions.append(write_permission(True, self.language))
        return ExperienceUnit(
            goal=fallback_goal(trajectory.task),
            intent=episode_intent(trajectory.task, zh),
            guidance=Procedure(
                name=trajectory.task,
                description="按顺序完成该任务的步骤。"
                if zh
                else "Steps that completed this task, in order.",
                steps=steps,
            ),
            conditions=Conditions(
                when=f"类似的任务：{trajectory.task}" if zh else f"Tasks like: {trajectory.task}",
                items=conditions,
            ),
            evidence=[EvidenceRef(trajectory_id=trajectory.id, step_span=span)],
            reliability=Reliability(label_source=trajectory.label_source()),
            types=["success"],
            application="procedure_reuse",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )

    def _from_llm(
        self, trajectory: Trajectory, context: FormationContext
    ) -> tuple[ExperienceUnit | None, str | None]:
        if self.llm is None:
            return None, None
        system = _SYSTEM.format(
            grounding_help=TRAJECTORY_GROUNDING_HELP,
            key_help=CONDITION_KEY_HELP,
            decision_guide_help=f"{DECISION_GUIDE_HELP}\n{PROCEDURE_GOAL_HELP}",
        )
        lang = language_help(self.language)
        if lang:
            system = f"{system}\n\n{lang}"
        prompt = (
            existing_help(context.existing)
            + "<trajectory>\n"
            + render_numbered_trajectory(trajectory)
            + "\n</trajectory>"
        )
        out = complete_json(self.llm, prompt, _ProcedureOut, system=system)
        if out is None:
            return None, f"{self.name}: no valid procedure returned"
        if not out.steps or not out.name.strip() or out.evidence_span is None:
            return None, None
        return (
            ExperienceUnit(
                title=out.title,
                goal=out.goal.strip(),
                intent=out.intent,
                guidance=Procedure(
                    name=out.name,
                    description=out.description,
                    steps=out.steps,
                    params=out.params,
                    preconditions=out.preconditions,
                    termination=out.termination,
                    analysis=out.analysis,
                    decision_guide=out.decision_guide,
                ),
                conditions=Conditions(
                    when=out.when, items=[c.to_condition() for c in out.conditions]
                ),
                evidence=[
                    EvidenceRef(
                        trajectory_id=trajectory.id, step_span=out.evidence_span, derived=True
                    )
                ],
                reliability=Reliability(label_source=trajectory.label_source()),
                types=["success"],
                application="procedure_reuse",
                formed_by=self.name,
                task_family=trajectory.task_family,
            ),
            None,
        )
