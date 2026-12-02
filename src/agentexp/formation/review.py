"""Review: score an experience unit as written and say what to change.

A unit that passed the formation checks is grounded in form (its spans exist, a document unit's
quote is in them) but not necessarily in substance: it may overreach what its evidence shows, be
too vague to act on, be scoped wider than its source supports, or restate a finding instead of
guiding a decision. The reviewer reads the unit next to the evidence it cites (passages of a
document, or steps of an execution trajectory) and scores it on a fixed rubric, with feedback a
person (or a later refinement) can act on. Units learned from a document are reviewed as they
are formed; ``ExperienceLibrary.review()`` reviews units already in the library.

The review is advisory. It reads text; it is not evidence that the unit works, so it changes
neither status nor reliability, and a review the model fails to give in valid form is left out
rather than guessed.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from pydantic import BaseModel, Field

from agentexp.formation.base import clip
from agentexp.io.documents import document_info
from agentexp.llm.base import LLM, complete_json
from agentexp.model import CriterionScore, ExperienceUnit, Precedent, Review, Trajectory

CRITERIA: dict[str, str] = {
    "faithfulness": "says only what the cited evidence supports; no invented facts, numbers, "
    "or causes, and results are not stated more strongly than the evidence shows",
    "actionability": "changes what an agent would do: a concrete decision, check, or step "
    "sequence, not a summary of findings or a description of the source",
    "applicability": "'when' and the conditions say precisely when it applies, no wider than "
    "the source's setting, and an agent could check them",
    "reasoning": "the analysis explains the problem and its cause, and the decision reasoning "
    "gives the signals, the trade-off, and when not to follow it",
    "generality": "stated so it transfers to differently worded tasks, without the source's "
    "specific values, names, or examples where they are incidental",
}

MAX_FEEDBACK = 1200
STEP_CHARS = 1500
EVIDENCE_CHARS = 12_000

_PROMPT = """You review an experience unit: guidance an LLM agent will receive in a later task.
Judge it as guidance, not as a summary.

Evidence it cites:
{evidence}

Unit ({form}, {origin}):
{guidance}
When it applies: {when}
Conditions:
{conditions}

Score the unit from 1 (poor) to 5 (excellent) on each criterion, with a one-sentence comment
that names the specific problem or strength:
{criteria}

Then give "feedback": two to four sentences a maintainer can act on. Say what is good, what is
wrong or missing, and how to fix it (for example: narrow the condition to X, drop the claim
about Y that the evidence does not show, add when not to follow it). Do not rewrite the unit.
Judge only against the evidence above; do not reward claims it does not support. If no evidence
is cited, score faithfulness by whether the unit makes specific claims it could not back, and
say in the comment that it cites none."""


class _ScoreOut(BaseModel):
    criterion: str
    score: int = Field(ge=1, le=5)
    comment: str = ""


class _ReviewOut(BaseModel):
    scores: list[_ScoreOut]
    feedback: str


TrajectoryLookup = Callable[[str], Trajectory | None]


class CandidateReviewer:
    """Reviews units against the trajectory steps they cite. Needs an LLM; one call per unit."""

    name = "review"

    def __init__(self, llm: LLM, *, criteria: dict[str, str] | None = None) -> None:
        self.llm = llm
        self.criteria = dict(criteria or CRITERIA)

    def review(self, unit: ExperienceUnit, trajectories: TrajectoryLookup) -> Review | None:
        """The review, or ``None`` if the model gave none in valid form (a missing criterion,
        an unknown one, a score outside 1-5, or an empty or over-long feedback)."""
        prompt = _PROMPT.format(
            evidence=_evidence(unit, trajectories) or "(none cited)",
            form=unit.form,
            origin=unit.origin.replace("_", " "),
            guidance=unit.guidance_text(),
            when=unit.conditions.when or "(not stated)",
            conditions="\n".join(
                f"- [{c.kind}{', essential' if c.essential else ''}] {c.statement}"
                for c in unit.conditions.items
            )
            or "(none)",
            criteria="\n".join(f"- {name}: {text}" for name, text in self.criteria.items()),
        )
        out = complete_json(self.llm, prompt, _ReviewOut)
        if out is None:
            return None
        scores = {s.criterion.strip().casefold(): s for s in out.scores}
        feedback = out.feedback.strip()
        if set(scores) != set(self.criteria) or not feedback or len(feedback) > MAX_FEEDBACK:
            return None
        criteria = [
            CriterionScore(criterion=name, score=scores[name].score, comment=scores[name].comment)
            for name in self.criteria
        ]
        return Review(
            score=round(sum(c.score for c in criteria) / len(criteria), 2),
            criteria=criteria,
            feedback=feedback,
            reviewer=self.llm.name,
        )

    def review_all(
        self, units: Sequence[ExperienceUnit], trajectories: TrajectoryLookup
    ) -> tuple[list[ExperienceUnit], list[str]]:
        """The units with their reviews attached, and an error for each unit left unreviewed."""
        reviewed: list[ExperienceUnit] = []
        errors: list[str] = []
        for unit in units:
            review = self.review(unit, trajectories)
            if review is None:
                errors.append(f"{self.name}: no valid review for {unit.id}")
                reviewed.append(unit)
            else:
                reviewed.append(unit.model_copy(update={"review": review}))
        return reviewed, errors


def _evidence(unit: ExperienceUnit, trajectories: TrajectoryLookup) -> str:
    """The cited steps, grouped by trajectory: passages of a document by their text, steps of
    an execution by action, observation, and error, under the task and its outcome."""
    refs = [(e.trajectory_id, e.step_span, e.role) for e in unit.evidence]
    if isinstance(unit.guidance, Precedent):
        refs.insert(0, (unit.guidance.trajectory_id, unit.guidance.step_span, "supports"))
    blocks: list[str] = []
    seen: set[tuple[str, int]] = set()
    total = 0
    for trajectory_id, span, role in refs:
        trajectory = trajectories(trajectory_id)
        if trajectory is None or not trajectory.steps:
            continue
        start, end = span if span is not None else (0, len(trajectory.steps) - 1)
        if not trajectory.span_exists((start, end)):
            continue
        info = document_info(trajectory)
        if info is not None:
            header = f"Document: {info.get('title') or trajectory.task} ({role})"
        else:
            header = f"Task: {trajectory.task} (outcome {trajectory.outcome}; {role})"
        lines = [header]
        for i in range(start, end + 1):
            if (trajectory_id, i) in seen:
                continue
            seen.add((trajectory_id, i))
            step = trajectory.steps[i]
            if info is not None:
                text = f"[{i}] {clip(step.observation, STEP_CHARS)}"
            else:
                text = f"[{i}] action: {clip(step.action, STEP_CHARS)}"
                if step.observation:
                    text += f"\n    observation: {clip(step.observation, STEP_CHARS)}"
                if step.error:
                    text += f"\n    error: {clip(step.error, STEP_CHARS)}"
            if total + len(text) > EVIDENCE_CHARS:
                lines.append("(further steps omitted)")
                blocks.append("\n".join(lines))
                return "\n\n".join(blocks)
            total += len(text)
            lines.append(text)
        if len(lines) > 1:
            blocks.append("\n".join(lines))
    return "\n\n".join(blocks)
