"""Facade orchestrating all seven Section 7.2 / Table 17 intrinsic experience quality audits."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

from agentexp.evaluation.models import (
    ActionabilityResult,
    ActionabilitySpec,
    ApplicabilityResult,
    AuditedClaim,
    CoherenceResult,
    CoherenceRevisionAudit,
    CorrectnessClaimSpec,
    CorrectnessResult,
    CoverageResult,
    EvidentialSupportResult,
    IntrinsicQualityReport,
    LabeledContext,
    RequirementSpec,
    UnitGroup,
    ValidityReference,
    ValidityResult,
)
from agentexp.evaluation.repo_quality import (
    ConflictDetector,
    RequirementMatcher,
    audit_coherence_revision,
    evaluate_coherence,
    evaluate_coverage,
    evaluate_validity,
)
from agentexp.evaluation.unit_quality import (
    ClaimRunner,
    DecisionChecker,
    RubricScorer,
    ScopeJudge,
    SupportVerifier,
    evaluate_actionability,
    evaluate_applicability,
    evaluate_correctness,
    evaluate_evidential_support,
)
from agentexp.llm.base import LLM
from agentexp.model import ExperienceUnit, Status
from agentexp.store.base import GraphStore
from agentexp.utilization.selection import ApplicabilityChecker

if TYPE_CHECKING:
    from agentexp.library import ExperienceLibrary


class IntrinsicQualityEvaluator:
    """Runs any subset or all seven Table 17 intrinsic quality audits over a store or library.

    Each audit question is evaluated against its pre-declared independent reference and reported
    separately in ``IntrinsicQualityReport`` (never collapsed into a single composite score).
    """

    def __init__(self, store: GraphStore, *, llm: LLM | None = None) -> None:
        self.store = store
        self.llm = llm

    @classmethod
    def from_library(
        cls, library: ExperienceLibrary, *, llm: LLM | None = None
    ) -> IntrinsicQualityEvaluator:
        return cls(library.store, llm=llm if llm is not None else library.llm)

    def _require_unit(self, unit_or_id: ExperienceUnit | str) -> ExperienceUnit:
        if isinstance(unit_or_id, ExperienceUnit):
            return unit_or_id
        unit = self.store.get_unit(unit_or_id)
        if unit is None:
            raise KeyError(f"no experience unit with id {unit_or_id!r}")
        return unit

    # --- Unit-level audits (§7.2.1) ---------------------------------------------------------

    def correctness(
        self,
        unit: ExperienceUnit | str,
        claims: Sequence[CorrectnessClaimSpec],
        *,
        runner: ClaimRunner | None = None,
        reference_description: str = "independent claim tests",
    ) -> CorrectnessResult:
        return evaluate_correctness(
            self._require_unit(unit),
            claims,
            runner=runner,
            llm=self.llm,
            reference_description=reference_description,
        )

    def evidential_support(
        self,
        unit: ExperienceUnit | str,
        claims: Sequence[AuditedClaim],
        *,
        verifier: SupportVerifier | None = None,
        reference_description: str = "linked source trajectories",
    ) -> EvidentialSupportResult:
        return evaluate_evidential_support(
            self._require_unit(unit),
            claims,
            self.store,
            verifier=verifier,
            llm=self.llm,
            reference_description=reference_description,
        )

    def actionability(
        self,
        unit: ExperienceUnit | str,
        spec: ActionabilitySpec,
        *,
        decision_checker: DecisionChecker | None = None,
        rubric_scorer: RubricScorer | None = None,
        include_aces_rubric: bool = False,
        reference_description: str = "pre-declared required decisions",
    ) -> ActionabilityResult:
        return evaluate_actionability(
            self._require_unit(unit),
            spec,
            decision_checker=decision_checker,
            rubric_scorer=rubric_scorer,
            llm=self.llm,
            include_aces_rubric=include_aces_rubric,
            reference_description=reference_description,
        )

    def applicability(
        self,
        unit: ExperienceUnit | str,
        contexts: Sequence[LabeledContext],
        *,
        checker: ApplicabilityChecker | None = None,
        scope_judge: ScopeJudge | None = None,
        reference_description: str = "independently labeled contexts",
    ) -> ApplicabilityResult:
        return evaluate_applicability(
            self._require_unit(unit),
            contexts,
            checker=checker,
            scope_judge=scope_judge,
            llm=self.llm,
            reference_description=reference_description,
        )

    # --- Repository-level audits (§7.2.2) ---------------------------------------------------

    def coverage(
        self,
        requirements: Sequence[RequirementSpec],
        *,
        matcher: RequirementMatcher | None = None,
        status: Status | Sequence[Status] | None = "admitted",
        reference_description: str = "independently specified requirements",
    ) -> CoverageResult:
        return evaluate_coverage(
            self.store,
            requirements,
            matcher=matcher,
            llm=self.llm,
            status=status,
            reference_description=reference_description,
        )

    def validity(
        self,
        reference: ValidityReference,
        *,
        check_evidence_spans: bool = True,
        reference_description: str = "pre-update fixed invalid and required-valid lists",
    ) -> ValidityResult:
        return evaluate_validity(
            self.store,
            reference,
            check_evidence_spans=check_evidence_spans,
            reference_description=reference_description,
        )

    def coherence(
        self,
        groups: Sequence[UnitGroup] | None = None,
        *,
        detector: ConflictDetector | None = None,
        reference_description: str = "unit groups with overlapping conditions",
        progress: Callable[[], None] | None = None,
    ) -> CoherenceResult:
        return evaluate_coherence(
            self.store,
            groups,
            detector=detector,
            llm=self.llm,
            reference_description=reference_description,
            progress=progress,
        )

    def coherence_revision(
        self, before: CoherenceResult, after: CoherenceResult
    ) -> CoherenceRevisionAudit:
        return audit_coherence_revision(before, after, self.store)

    # --- Combined runner --------------------------------------------------------------------

    def evaluate_all(
        self,
        *,
        correctness_specs: Mapping[str, Sequence[CorrectnessClaimSpec]] | None = None,
        support_specs: Mapping[str, Sequence[AuditedClaim]] | None = None,
        actionability_specs: Mapping[str, ActionabilitySpec] | None = None,
        applicability_specs: Mapping[str, Sequence[LabeledContext]] | None = None,
        coverage_requirements: Sequence[RequirementSpec] | None = None,
        validity_reference: ValidityReference | None = None,
        coherence_groups: Sequence[UnitGroup] | None = None,
        before_coherence: CoherenceResult | None = None,
        run_coherence: bool = False,
    ) -> IntrinsicQualityReport:
        """Run all configured audits and assemble a separate-per-question report."""
        correctness_res = {
            uid: self.correctness(uid, specs)
            for uid, specs in (correctness_specs or {}).items()
        }
        support_res = {
            uid: self.evidential_support(uid, claims)
            for uid, claims in (support_specs or {}).items()
        }
        actionability_res = {
            uid: self.actionability(uid, spec)
            for uid, spec in (actionability_specs or {}).items()
        }
        applicability_res = {
            uid: self.applicability(uid, ctxs)
            for uid, ctxs in (applicability_specs or {}).items()
        }
        coverage_res = (
            self.coverage(coverage_requirements) if coverage_requirements is not None else None
        )
        validity_res = self.validity(validity_reference) if validity_reference is not None else None

        coherence_res: CoherenceResult | None = None
        if coherence_groups is not None or run_coherence:
            coherence_res = self.coherence(coherence_groups)

        revision_res: CoherenceRevisionAudit | None = None
        if before_coherence is not None and coherence_res is not None:
            revision_res = self.coherence_revision(before_coherence, coherence_res)

        return IntrinsicQualityReport(
            correctness=correctness_res,
            evidential_support=support_res,
            actionability=actionability_res,
            applicability=applicability_res,
            coverage=coverage_res,
            validity=validity_res,
            coherence=coherence_res,
            coherence_revision=revision_res,
        )
