"""Semantic-level experience: abstract lessons from one trajectory (reflection), from a pair with
opposite outcomes (comparison), or from a group of related trajectories (generalization)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DECISION_GUIDE_HELP,
    DEFAULT_LANGUAGE,
    TRAJECTORY_GROUNDING_HELP,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    Spans,
    existing_help,
    language_help,
    outcome_types,
    render_numbered_trajectory,
)
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceType,
    ExperienceUnit,
    Granularity,
    Lesson,
    Reliability,
    StepSpan,
    Trajectory,
)

_RULES = """Each lesson must:
- be about one problem or decision, complete on its own: "text" says what to do, avoid, or
  check, in one or two sentences readable without these trajectories;
- state when it applies, scoped no wider than the evidence supports (one success does not show
  that every similar failure has the same cause);
- cite ONLY valid supporting step spans [start, end] (0-based, inclusive) within each
  trajectory's stated valid step index range.
{grounding_help}
{decision_guide_help}
{key_help}
Return at most {n} lessons, one per distinct problem. If nothing reusable can be learned, return
an empty list."""


def _rules(n: int, language: str) -> str:
    """The lesson rules, requiring analysis and optional grounded decision_guide."""
    rules = _RULES.format(
        grounding_help=TRAJECTORY_GROUNDING_HELP,
        key_help=CONDITION_KEY_HELP,
        decision_guide_help=DECISION_GUIDE_HELP,
        n=n,
    )
    lang = language_help(language)
    return f"{rules}\n\n{lang}" if lang else rules


class _LessonOut(ReasonedOut):
    text: str
    when: str
    conditions: list[ConditionOut] = []
    evidence_spans: Spans = []
    types: list[ExperienceType] = []
    granularity: Granularity = "task"


class _LessonsOut(BaseModel):
    lessons: list[_LessonOut]


class _Cite(BaseModel):
    trajectory: str
    span: StepSpan


class _MultiLessonOut(ReasonedOut):
    text: str
    when: str
    conditions: list[ConditionOut] = []
    evidence: list[_Cite] = []
    types: list[ExperienceType] = []
    granularity: Granularity = "task"


class _MultiLessonsOut(BaseModel):
    lessons: list[_MultiLessonOut]


def _lesson_unit(
    out: _LessonOut | _MultiLessonOut,
    evidence: list[EvidenceRef],
    types: list[ExperienceType],
    trajectory: Trajectory,
    formed_by: str,
) -> ExperienceUnit:
    return ExperienceUnit(
        title=out.title,
        goal=out.goal.strip(),
        intent=out.intent,
        guidance=Lesson(text=out.text, analysis=out.analysis, decision_guide=out.decision_guide),
        conditions=Conditions(when=out.when, items=[c.to_condition() for c in out.conditions]),
        evidence=evidence,
        reliability=Reliability(label_source=trajectory.label_source()),
        types=out.types or types,
        granularity=out.granularity,
        application="decision",
        formed_by=formed_by,
        task_family=trajectory.task_family,
    )


class ReflectiveLessonFormer:
    """Reflects on one trajectory and its feedback (Reflexion-style, but retained across
    episodes). Needs an LLM."""

    name = "reflective"

    def __init__(
        self, llm: LLM, max_lessons: int = 3, *, language: str = DEFAULT_LANGUAGE
    ) -> None:
        self.llm = llm
        self.language = language
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        system = (
            "Form reusable experience for an LLM agent from a single task trajectory.\n\n"
            + _rules(self.max_lessons, self.language)
        )
        prompt = (
            existing_help(context)
            + "<trajectory>\n"
            + render_numbered_trajectory(trajectory)
            + "\n</trajectory>"
        )
        out = complete_json(self.llm, prompt, _LessonsOut, system=system)
        if out is None:
            return FormationResult(errors=[f"{self.name}: no valid lessons returned"])
        units = [
            _lesson_unit(
                lesson,
                [
                    EvidenceRef(trajectory_id=trajectory.id, step_span=span, derived=True)
                    for span in lesson.evidence_spans
                ],
                outcome_types(trajectory),
                trajectory,
                self.name,
            )
            for lesson in out.lessons[: self.max_lessons]
        ]
        return FormationResult(units=units)


class ContrastiveLessonFormer:
    """Compares the trajectory with an earlier attempt at a comparable task that ended the other
    way (ExpeL/AutoGuide-style). Does nothing when no such attempt is available."""

    name = "contrastive"

    def __init__(
        self, llm: LLM, max_lessons: int = 2, *, language: str = DEFAULT_LANGUAGE
    ) -> None:
        self.llm = llm
        self.language = language
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        other = _opposite(trajectory, context.history)
        if other is None:
            return FormationResult()
        labels = {"A": trajectory, "B": other}
        same_attempt = (
            trajectory.attempt_group is not None
            and trajectory.attempt_group == other.attempt_group
        )
        pairing_note = (
            "Attempts A and B are retries of the same task (same attempt_group)."
            if same_attempt
            else "Attempts A and B share only a broad task_family and may be different tasks."
        )
        system = (
            "Compare two task attempts that ended differently. Extract reusable lessons ONLY if "
            "a concrete, directly observed difference in strategy, diagnosis, or verification "
            "between A and B explains the outcome difference. Before writing a lesson, verify "
            "that the contrasted action or observation actually differs between the cited steps "
            "of A and B (and cite BOTH A and B); never claim A did X and B omitted X unless both "
            "are directly visible in their cited spans. If A and B are different tasks or bugs "
            "whose outcomes are explained by task difficulty, environment, or unrelated code "
            "rather than a shared transferable decision directly visible in their steps, return "
            'an empty list rather than fabricating a contrast. Cite evidence as '
            '{"trajectory": "A" or "B", "span": [start, end]}, keeping each span strictly within '
            "that trajectory's stated valid step indices.\n\n"
            + _rules(self.max_lessons, self.language)
        )
        prompt = (
            existing_help(context, corroborate=True)
            + f"{pairing_note}\n\n"
            f'<attempt id="A" outcome="{trajectory.outcome}">\n'
            f"{render_numbered_trajectory(trajectory)}\n</attempt>\n\n"
            f'<attempt id="B" outcome="{other.outcome}">\n'
            f"{render_numbered_trajectory(other)}\n</attempt>"
        )
        return _multi(
            self.llm,
            prompt,
            labels,
            trajectory,
            self.name,
            ["comparative"],
            self.max_lessons,
            system=system,
        )


class GeneralizingLessonFormer:
    """Abstracts lessons shared by a group of related trajectories (same task family). Does
    nothing until ``min_group`` trajectories are available."""

    name = "generalizing"

    def __init__(
        self,
        llm: LLM,
        min_group: int = 3,
        max_lessons: int = 3,
        *,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.llm = llm
        self.language = language
        self.min_group = min_group
        self.max_lessons = max_lessons

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        group = [trajectory] + [
            t
            for t in context.history
            if t.id != trajectory.id
            and trajectory.task_family is not None
            and t.task_family == trajectory.task_family
        ]
        if len(group) < self.min_group:
            return FormationResult()
        labels = {f"T{i + 1}": t for i, t in enumerate(group)}
        body = "\n\n".join(
            f"<{label} outcome=\"{t.outcome}\">\n{render_numbered_trajectory(t)}\n</{label}>"
            for label, t in labels.items()
        )
        system = (
            "Abstract reusable cross-trajectory lessons supported by MULTIPLE trajectories from "
            "related tasks. Only propose a lesson if at least two distinct trajectories directly "
            "exhibit the shared pattern inside their cited spans and existing experience does not "
            "already cover it; do not report a finding only one trajectory shows, or lump "
            "unrelated bug types or failure causes into one over-broad lesson. Cite evidence as "
            '{"trajectory": "T1", "span": [start, end]} for every supporting trajectory (at least '
            "2 distinct trajectories), keeping each span strictly within that trajectory's stated "
            "valid step indices.\n\n"
            + _rules(self.max_lessons, self.language)
        )
        prompt = existing_help(context, corroborate=True) + body
        return _multi(
            self.llm,
            prompt,
            labels,
            trajectory,
            self.name,
            [],
            self.max_lessons,
            system=system,
        )


def _resolve_label(raw: str, labels: dict[str, Trajectory]) -> str | None:
    """Resolve a model-written trajectory label (e.g. ``"a"``, ``" T1"``, ``"attempt_A"``)."""
    key = raw.strip().upper()
    if key in labels:
        return key
    for prefix in ("ATTEMPT_", "ATTEMPT "):
        if key.startswith(prefix) and (short := key[len(prefix) :].strip()) in labels:
            return short
    return None


def _multi(
    llm: LLM,
    prompt: str,
    labels: dict[str, Trajectory],
    trajectory: Trajectory,
    formed_by: str,
    types: list[ExperienceType],
    max_lessons: int,
    *,
    system: str | None = None,
    min_trajectories: int = 2,
) -> FormationResult:
    out = complete_json(llm, prompt, _MultiLessonsOut, system=system)
    if out is None:
        return FormationResult(errors=[f"{formed_by}: no valid lessons returned"])
    units = []
    rejected = []
    for lesson in out.lessons[:max_lessons]:
        evidence = [
            EvidenceRef(trajectory_id=labels[label].id, step_span=c.span, derived=True)
            for c in lesson.evidence
            if (label := _resolve_label(c.trajectory, labels)) is not None
        ]
        unit = _lesson_unit(lesson, evidence, types, trajectory, formed_by)
        distinct = {e.trajectory_id for e in evidence}
        if len(distinct) < min_trajectories:
            msg = (
                f"{formed_by} lesson must cite at least "
                f"{min_trajectories} distinct trajectories"
            )
            rejected.append((unit, msg))
            continue
        units.append(unit)
    return FormationResult(units=units, rejected=rejected)


def _opposite(trajectory: Trajectory, history: Sequence[Trajectory]) -> Trajectory | None:
    """The latest attempt that ended the other way: at the same goal if one is recorded
    (same ``attempt_group``), else in the same task family. Without either, nothing says two
    trajectories are comparable, and a contrast between unrelated tasks would credit the
    outcome to whatever differs between them."""
    wanted = {"success": "failure", "failure": "success"}.get(trajectory.outcome)
    if wanted is None:
        return None
    others = [t for t in history if t.id != trajectory.id and t.outcome == wanted]
    for same in (
        lambda t: trajectory.attempt_group is not None
        and t.attempt_group == trajectory.attempt_group,
        lambda t: trajectory.task_family is not None and t.task_family == trajectory.task_family,
    ):
        matches = [t for t in others if same(t)]
        if matches:
            return matches[-1]
    return None
