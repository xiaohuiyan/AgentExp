"""Formation: Form(T_k, R_k, H_<k) -> candidate units E_k."""

from __future__ import annotations

from collections.abc import Sequence

from agentexp.formation.base import FormationContext, FormationResult, Former
from agentexp.formation.checks import check_candidate
from agentexp.formation.corrective import CorrectiveFormer
from agentexp.formation.lesson import (
    ContrastiveLessonFormer,
    GeneralizingLessonFormer,
    ReflectiveLessonFormer,
)
from agentexp.formation.precedent import PrecedentFormer
from agentexp.formation.procedure import ProcedureFormer, Verifier
from agentexp.llm.base import LLM, LLMError
from agentexp.model import Trajectory


def default_formers(llm: LLM | None = None) -> list[Former]:
    """Heuristic formers work offline; an LLM adds reflection, comparison, generalization, and
    parameterized procedures."""
    formers: list[Former] = [PrecedentFormer(), CorrectiveFormer(llm), ProcedureFormer(llm)]
    if llm is not None:
        formers += [
            ReflectiveLessonFormer(llm),
            ContrastiveLessonFormer(llm),
            GeneralizingLessonFormer(llm),
        ]
    return formers


def form(
    trajectory: Trajectory,
    formers: Sequence[Former] | None = None,
    context: FormationContext | None = None,
) -> FormationResult:
    """Run the formers and keep the candidates that pass the formation checks."""
    context = context or FormationContext()
    formers = default_formers() if formers is None else formers
    raw = FormationResult()
    for former in formers:
        try:
            raw.extend(former.form(trajectory, context))
        except LLMError as exc:
            raw.errors.append(f"{former.name}: {exc}")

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
            result.units.append(unit)
    kept = {u.id for u in result.units}
    result.relations = [r for r in raw.relations if r.src in kept and r.dst in kept]
    return result


__all__ = [
    "ContrastiveLessonFormer",
    "CorrectiveFormer",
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
