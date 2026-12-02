"""Trajectory-level experience: keep a trajectory segment as a precedent to consult."""

from __future__ import annotations

from agentexp.formation.base import (
    FormationContext,
    FormationResult,
    clip,
    normalize_error,
    outcome_types,
)
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Precedent,
    Reliability,
    Trajectory,
)


class PrecedentFormer:
    """Selects the informative segment of a finished trajectory and summarizes it.

    After a recovered failure, the segment runs from the first error to the end, so the
    precedent shows the diagnosis and repair rather than the routine setup before it.
    """

    name = "precedent"

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        if not trajectory.steps or trajectory.outcome == "unknown":
            return FormationResult()
        last = len(trajectory.steps) - 1
        errors = trajectory.errors()
        start = errors[0][0] if errors and trajectory.outcome == "success" else 0
        span = (start, last)
        summary = f"{trajectory.outcome.capitalize()} attempt at: {trajectory.task}."
        if len(trajectory.steps) == 1 and trajectory.output:
            # A single-turn answer: its steps say nothing ("answer"); what was answered does.
            summary += f" Answer: {clip(trajectory.output, 240)}"
        else:
            actions = "; ".join(clip(s.action, 80) for s in trajectory.steps[start:])
            summary += f" Steps: {actions}."
        when = f"Tasks like: {trajectory.task}"
        if errors:
            summary += f" First error: {errors[0][1]}."
            when += f"; after observing an error like: {normalize_error(errors[0][1])}"
        verdict = next(
            (f.text for f in trajectory.feedback if f.step_span is None and f.text.strip()), None
        )
        if verdict:
            summary += f" Feedback: {clip(verdict.strip(), 160)}"
        unit = ExperienceUnit(
            guidance=Precedent(trajectory_id=trajectory.id, step_span=span, summary=summary),
            conditions=Conditions(
                when=when,
                items=[
                    Condition(
                        kind="tool",
                        statement=f"the {tool} tool is available",
                        key=f"tool:{tool}",
                        essential=False,
                    )
                    for tool in trajectory.executor.tools
                ],
            ),
            evidence=[EvidenceRef(trajectory_id=trajectory.id, step_span=span)],
            reliability=Reliability(label_source=trajectory.label_source()),
            types=outcome_types(trajectory),
            granularity="task" if start == 0 else "subtask",
            application="generation",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )
        return FormationResult(units=[unit])
