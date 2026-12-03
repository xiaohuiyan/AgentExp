"""Formation: Form(T_k, R_k, H_<k) -> candidate units E_k."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agentexp.formation.base import (
    DEFAULT_LANGUAGE,
    FormationContext,
    FormationResult,
    Former,
)
from agentexp.formation.checks import check_candidate
from agentexp.formation.corrective import CorrectiveFormer
from agentexp.formation.document import DocumentFormer
from agentexp.formation.lesson import (
    ContrastiveLessonFormer,
    GeneralizingLessonFormer,
    ReflectiveLessonFormer,
)
from agentexp.formation.precedent import PrecedentFormer
from agentexp.formation.procedure import ProcedureFormer, Verifier
from agentexp.llm.base import LLM, LLMError
from agentexp.model import ExperienceUnit, Precedent, Trajectory


def default_formers(
    llm: LLM | None = None, *, language: str = DEFAULT_LANGUAGE
) -> list[Former]:
    """Heuristic formers work offline; an LLM adds reflection, comparison, generalization, and
    parameterized procedures. ``language`` is what they write experience in (see
    ``DEFAULT_LANGUAGE``)."""
    formers: list[Former] = [
        PrecedentFormer(language),
        CorrectiveFormer(llm, language=language),
        ProcedureFormer(llm, language=language),
    ]
    if llm is not None:
        formers += [
            ReflectiveLessonFormer(llm, language=language),
            ContrastiveLessonFormer(llm, language=language),
            GeneralizingLessonFormer(llm, language=language),
        ]
    return formers


def form(
    trajectory: Trajectory,
    formers: Sequence[Former] | None = None,
    context: FormationContext | None = None,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> FormationResult:
    """Run the formers and keep the candidates that pass the formation checks.
    ``progress(done, total)`` counts the formers run."""
    context = context or FormationContext()
    formers = default_formers() if formers is None else formers
    raw = FormationResult()
    for done, former in enumerate(formers):
        if progress is not None:
            progress(done, len(formers))
        try:
            raw.extend(former.form(trajectory, context))
        except LLMError as exc:
            raw.errors.append(f"{former.name}: {exc}")
    if progress is not None:
        progress(len(formers), len(formers))

    known = {t.id: t for t in context.history}
    known.update({t.id: t for t in raw.trajectories})
    known[trajectory.id] = trajectory
    result = FormationResult(
        trajectories=raw.trajectories, rejected=raw.rejected, errors=raw.errors
    )
    for unit in raw.units:
        problems = check_candidate(unit, known)
        if problems:
            result.rejected.append((unit, "; ".join(problems)))
        else:
            result.units.append(_with_producers(unit, trajectory, known))
    kept = {u.id for u in result.units}
    result.relations = [r for r in raw.relations if r.src in kept and r.dst in kept]
    return result


def _with_producers(
    unit: ExperienceUnit, trajectory: Trajectory, known: dict[str, Trajectory]
) -> ExperienceUnit:
    """Record the executor models whose trajectories the unit cites (or, citing none, the one
    it was formed from), unless the former already did."""
    if unit.producers:
        return unit
    cited = [e.trajectory_id for e in unit.evidence]
    if isinstance(unit.guidance, Precedent):
        cited.append(unit.guidance.trajectory_id)
    sources = [known[i] for i in cited if i in known] or [trajectory]
    models = sorted({t.executor.model for t in sources if t.executor.model})
    return unit.model_copy(update={"producers": models}) if models else unit


__all__ = [
    "ContrastiveLessonFormer",
    "DEFAULT_LANGUAGE",
    "CorrectiveFormer",
    "DocumentFormer",
    "FormationContext",
    "FormationResult",
    "Former",
    "GeneralizingLessonFormer",
    "PrecedentFormer",
    "ProcedureFormer",
    "ReflectiveLessonFormer",
    "Verifier",
    "check_candidate",
    "default_formers",
    "form",
]
