"""Unit tests for Section 7.2 (Table 17 & Table 19) intrinsic experience quality metrics."""

from __future__ import annotations

import json

import pytest

from agentexp.evaluation import (
    ActionabilitySpec,
    AuditedClaim,
    ClaimTestCase,
    CorrectnessClaimSpec,
    IntrinsicQualityEvaluator,
    LabeledContext,
    QualityReference,
    RequiredDecision,
    RequirementSpec,
    UnitGroup,
    ValidityReference,
    audit_coherence_revision,
    evaluate_actionability,
    evaluate_applicability,
    evaluate_coherence,
    evaluate_correctness,
    evaluate_coverage,
    evaluate_evidential_support,
    evaluate_validity,
)
from agentexp.llm.base import ScriptedLLM
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Procedure,
    Relation,
    Step,
    Trajectory,
)
from agentexp.store.sqlite import SQLiteGraphStore
from agentexp.utilization.context import Context


@pytest.fixture
def mem_store() -> SQLiteGraphStore:
    store = SQLiteGraphStore(":memory:")
    yield store
    store.close()


def _admit(store: SQLiteGraphStore, unit: ExperienceUnit) -> ExperienceUnit:
    admitted = unit.model_copy(update={"status": "admitted"})
    store.put_unit(admitted, operation="admit", reason="test fixture")
    return admitted


# ---------------------------------------------------------------------------
# 1. Correctness (g_i)
# ---------------------------------------------------------------------------


def test_correctness_counts_per_claim_and_respects_prerequisites():
    unit = ExperienceUnit(
        guidance=Procedure(
            name="safe_retry",
            steps=["Check HTTP method is GET", "Retry once after 1s"],
        ),
        conditions=Conditions(when="search request times out"),
    )
    claims = [
        # Claim 1 has 5 passing tests -> counts as 1 passed claim (not 5!)
        CorrectnessClaimSpec(
            claim_id="c1",
            text="GET requests succeed on retry",
            tests=[
                ClaimTestCase(
                    case_id=f"t{i}",
                    expected_output="ok",
                    observed_output="ok",
                )
                for i in range(5)
            ],
        ),
        # Claim 2 has a failing test where prerequisites did NOT hold -> must NOT refute claim
        CorrectnessClaimSpec(
            claim_id="c2",
            text="Does not double-charge on payment",
            tests=[
                ClaimTestCase(
                    case_id="t_prereq_false",
                    prerequisites_held=False,
                    guidance_followed=True,
                    expected_output="no_charge",
                    observed_output="double_charged",
                )
            ],
        ),
        # Claim 3 has a failing test with action_issue="illegal_step" -> counts as 1 failed claim
        CorrectnessClaimSpec(
            claim_id="c3",
            text="Backoff delay is valid",
            tests=[
                ClaimTestCase(
                    case_id="t_illegal",
                    prerequisites_held=True,
                    guidance_followed=True,
                    action_issue="illegal_step",
                )
            ],
        ),
        # Claim 4 has no tests -> counts as 1 untested claim
        CorrectnessClaimSpec(claim_id="c4", text="Logs retry attempt", tests=[]),
    ]

    result = evaluate_correctness(unit, claims)
    assert result.counting_unit == "claim"
    assert result.denominator == 4
    assert result.passed == 1
    assert result.unresolved == 1  # c2 had no applicable test
    assert result.failed == 1
    assert result.untested == 1
    assert result.passed_rate == pytest.approx(0.25)
    assert result.failed_rate == pytest.approx(0.25)
    assert result.verdicts[2].action_issues == ["illegal_step"]


# ---------------------------------------------------------------------------
# 2. Evidential Support (e_i)
# ---------------------------------------------------------------------------


def test_evidential_support_stratifies_observations_and_inferred(mem_store: SQLiteGraphStore):
    traj = Trajectory(
        task="Fix ModuleNotFoundError in shop-api tests",
        steps=[
            Step(
                action="pytest",
                observation="ModuleNotFoundError: No module named 'requests'",
                error="ModuleNotFoundError: requests",
            ),
            Step(
                action="pip install requests && pytest",
                observation="12 passed in 0.8s",
            ),
        ],
        outcome="success",
    )
    mem_store.put_trajectory(traj)

    unit = ExperienceUnit(
        guidance=Lesson(
            text="Check missing dependencies like requests before editing application code."
        ),
        conditions=Conditions(when="pytest fails with ModuleNotFoundError"),
        evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 1), role="supports")],
    )

    claims = [
        AuditedClaim(
            claim_id="obs1",
            text="The dependency requests was absent during pytest.",
            kind="observation",
            target_entities=["requests", "ModuleNotFoundError"],
        ),
        AuditedClaim(
            claim_id="inf1",
            text="Check dependencies in comparable failures across Rust workspaces.",
            kind="inferred",
        ),
    ]

    res = evaluate_evidential_support(unit, claims, mem_store)
    assert res.denominator == 2
    assert res.observations.total == 1
    assert res.observations.supported == 1
    assert res.observations.supported_rate == pytest.approx(1.0)
    # Inferred claim about Rust workspaces was NOT tested -> uncheckable, NOT contradicted
    assert res.inferred.total == 1
    assert res.inferred.uncheckable == 1
    assert res.inferred.contradicted == 0
    assert res.inferred.uncheckable_rate == pytest.approx(1.0)


def test_evidential_support_with_llm_and_missing_trajectory(mem_store: SQLiteGraphStore):
    unit = ExperienceUnit(
        guidance=Lesson(text="Restart worker on OOM."),
        conditions=Conditions(when="worker crashes"),
        evidence=[EvidenceRef(trajectory_id="traj_missing", step_span=(0, 0))],
    )
    claims = [AuditedClaim(claim_id="c1", text="Worker hit OOM.", kind="observation")]
    res = evaluate_evidential_support(unit, claims, mem_store)
    assert res.missing_trajectories == ["traj_missing"]
    assert res.observations.uncheckable == 1


# ---------------------------------------------------------------------------
# 3. Actionability (g_i)
# ---------------------------------------------------------------------------


def test_actionability_uses_guidance_and_permitted_sources():
    unit = ExperienceUnit(
        guidance=Procedure(
            name="checkout_order",
            steps=[
                "Verify shipping address before submitting.",
                "Ask user approval before charging the payment card.",
            ],
        ),
        conditions=Conditions(when="completing an online checkout"),
    )
    spec = ActionabilitySpec(
        executor="gpt-4o",
        tools=["cart_api", "payment_api"],
        permitted_sources={
            "payment_api_docs": "Order is confirmed when status == 'CONFIRMED' and receipt_id is returned."
        },
        decisions=[
            RequiredDecision(
                decision_id="d1",
                description="Which steps need user approval",
                keywords=["user approval"],
            ),
            RequiredDecision(
                decision_id="d2",
                description="What counts as a confirmed order",
                keywords=["receipt_id", "CONFIRMED"],
            ),
            RequiredDecision(
                decision_id="d3",
                description="Which fallback currency to use on FX failure",
                keywords=["fallback currency", "FX"],
            ),
        ],
    )

    res = evaluate_actionability(unit, spec)
    assert res.denominator == 3
    assert res.answered == 2
    assert res.missing == 1
    assert res.unresolved == 0
    assert res.answered_rate == pytest.approx(2 / 3)
    assert res.verdicts[0].source == "guidance"
    assert res.verdicts[1].source == "permitted_source:payment_api_docs"
    assert res.verdicts[2].status == "missing"


def test_actionability_aces_rubric_with_scripted_llm():
    llm = ScriptedLLM(
        responses=[
            json.dumps({"status": "answered", "source": "guidance", "reason": "explicitly stated"}),
            json.dumps(
                {
                    "items": [
                        {"criterion": "clarity", "passed": True, "score": 0.9, "reason": "clear"},
                        {
                            "criterion": "failure_responses",
                            "passed": False,
                            "score": 0.3,
                            "reason": "missing fallback",
                        },
                    ]
                }
            ),
        ]
    )
    unit = ExperienceUnit(
        guidance=Lesson(text="Ask user approval before payment."),
        conditions=Conditions(when="checkout"),
    )
    spec = ActionabilitySpec(
        executor="claude",
        decisions=[RequiredDecision(decision_id="d1", description="When to ask approval")],
    )
    res = evaluate_actionability(unit, spec, llm=llm, include_aces_rubric=True)
    assert res.answered == 1
    assert len(res.rubric_scores) == 2
    assert res.rubric_scores[0].passed is True
    assert res.rubric_scores[1].passed is False


# ---------------------------------------------------------------------------
# 4. Applicability (c_i)
# ---------------------------------------------------------------------------


def test_applicability_over_under_inclusion_and_paired_contexts():
    # Unit only checks fact:page=search, missing the idempotency check -> over-includes payment?
    # Here we test exact keyed condition: fact:is_read_only=True
    unit = ExperienceUnit(
        guidance=Lesson(text="Retry timed-out request once."),
        conditions=Conditions(
            when="timed-out read-only request",
            items=[
                Condition(
                    kind="environment",
                    statement="request is read-only",
                    essential=True,
                    key="fact:is_read_only=True",
                )
            ],
        ),
    )

    contexts = [
        # Decisive flip pair: search page (read-only=True) vs payment page (read-only=False)
        LabeledContext(
            context_id="ctx1",
            task="Search catalog timed out",
            context=Context(facts={"is_read_only": True}),
            reference_applies=True,
            pair_id="p_flip",
            pair_kind="decisive_flip",
        ),
        LabeledContext(
            context_id="ctx2",
            task="Submit payment timed out",
            context=Context(facts={"is_read_only": False}),
            reference_applies=False,
            pair_id="p_flip",
            pair_kind="decisive_flip",
        ),
        # Over-inclusion case: read_only=True in facts, but reference says False (e.g. rate-limited)
        LabeledContext(
            context_id="ctx3",
            task="Rate-limited search request",
            context=Context(facts={"is_read_only": True}),
            reference_applies=False,
        ),
        # Unresolved case: fact not present in context
        LabeledContext(
            context_id="ctx4",
            task="Unknown endpoint timed out",
            context=Context(facts={}),
            reference_applies=True,
        ),
        # Unlabeled case: reference_applies is None
        LabeledContext(
            context_id="ctx5",
            task="Unannotated endpoint",
            context=Context(facts={"is_read_only": True}),
            reference_applies=None,
        ),
    ]

    res = evaluate_applicability(unit, contexts)
    assert res.denominator == 5
    assert res.reference_applicable == 2  # ctx1, ctx4
    assert res.reference_inapplicable == 2  # ctx2, ctx3
    assert res.unlabeled == 1  # ctx5
    assert res.unresolved == 1  # ctx4
    assert res.wrongly_admitted == 1  # ctx3
    assert res.wrongly_excluded == 0
    assert res.wrongly_admitted_rate == pytest.approx(0.5)
    assert res.wrongly_excluded_rate == pytest.approx(0.0)
    assert res.decisive_flip_pairs == 1
    assert res.decisive_flip_passed == 1
    assert res.decisive_flip_accuracy == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Coverage (g_i, c_i)
# ---------------------------------------------------------------------------


def test_coverage_counts_each_requirement_once_and_checks_conditions(mem_store: SQLiteGraphStore):
    # Two units cover the exact same requirement (session expiry) -> must only count once!
    _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Refresh the auth token when session expires."),
            conditions=Conditions(when="HTTP 401 session expired on web task"),
        ),
    )
    _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Re-login to refresh the auth token on session timeout."),
            conditions=Conditions(when="HTTP 401 session expired"),
        ),
    )
    # One unit partially covers layout change (missing necessary condition 'fallback selector')
    _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Re-inspect DOM when page layout changes."),
            conditions=Conditions(when="element not found"),
        ),
    )

    requirements = [
        RequirementSpec(
            requirement_id="r1",
            description="Handle expired sessions by refreshing auth token",
            weight=2.0,
            necessary_conditions=["HTTP 401"],
            keywords=["auth token", "session"],
        ),
        RequirementSpec(
            requirement_id="r2",
            description="Handle changed page layouts",
            weight=1.0,
            necessary_conditions=["fallback selector"],
            keywords=["DOM", "layout"],
        ),
        RequirementSpec(
            requirement_id="r3",
            description="Handle CAPTCHA challenges safely",
            weight=1.0,
            keywords=["CAPTCHA"],
        ),
    ]

    res = evaluate_coverage(mem_store, requirements)
    assert res.denominator == 3
    assert res.total_weight == pytest.approx(4.0)
    assert res.covered == 1  # r1 counted once despite 2 units
    assert len(res.verdicts[0].covering_unit_ids) == 2
    assert res.verdicts[0].credit == pytest.approx(1.0)
    assert res.partial == 1  # r2 missing necessary condition
    assert 0.0 < res.verdicts[1].credit < 1.0
    assert res.uncovered == 1  # r3
    assert res.weighted_coverage is not None
    assert 0.5 < res.weighted_coverage < 0.75


# ---------------------------------------------------------------------------
# 6. Validity (e_i, r_i)
# ---------------------------------------------------------------------------


def test_validity_two_sided_prevents_clearing_store(mem_store: SQLiteGraphStore):
    traj = Trajectory(
        task="Verify checkout address",
        steps=[Step(action="check_address", observation="address valid")],
        outcome="success",
    )
    mem_store.put_trajectory(traj)

    bad = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Skip address check to save time."),
            conditions=Conditions(when="checkout"),
        ),
    )
    good = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Always verify shipping address before payment."),
            conditions=Conditions(when="checkout"),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0), role="supports")],
        ),
    )

    ref = ValidityReference(known_invalid=[bad.id], required_valid=[good.id])

    # Before repair: bad is still admitted -> fails selective repair
    before = evaluate_validity(mem_store, ref)
    assert before.invalid_still_valid == 1
    assert before.valid_preserved == 1
    assert before.selective_repair_success is False

    # After retiring ONLY bad: passes selective repair
    mem_store.update_unit(
        bad.model_copy(update={"status": "retired"}),
        operation="retire",
        reason="unsafe guidance",
    )
    after = evaluate_validity(mem_store, ref)
    assert after.invalid_removed == 1
    assert after.valid_preserved == 1
    assert after.selective_repair_success is True

    # If good loses its evidence (or is retired), selective repair fails!
    mem_store.update_unit(
        good.model_copy(update={"evidence": []}),
        operation="revise",
        reason="dropped evidence",
    )
    damaged = evaluate_validity(mem_store, ref)
    assert damaged.valid_lost_or_damaged == 1
    assert damaged.verdicts[1].status == "valid_evidence_lost"
    assert damaged.selective_repair_success is False


# ---------------------------------------------------------------------------
# 7. Coherence (g_i, c_i) & Revision Traceability
# ---------------------------------------------------------------------------


def test_coherence_detector_metrics_and_revision_traceability(mem_store: SQLiteGraphStore):
    u1 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Always retry failed HTTP requests 3 times."),
            conditions=Conditions(when="HTTP request timeout"),
            task_family="web",
        ),
    )
    u2 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Never retry failed HTTP requests."),
            conditions=Conditions(when="HTTP request timeout"),
            task_family="web",
        ),
    )
    u3 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Use curl for GET checks."),
            conditions=Conditions(when="HTTP request timeout"),
            task_family="web",
        ),
    )
    u4 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Use httpx for GET checks."),
            conditions=Conditions(when="HTTP request timeout"),
            task_family="web",
        ),
    )
    mem_store.add_relation(
        Relation(type="contradicts", src=u1.id, dst=u2.id, check="declared", note="retry policy")
    )
    mem_store.add_relation(
        Relation(type="alternative_to", src=u3.id, dst=u4.id, check="declared", note="http client")
    )

    groups = [
        UnitGroup(
            group_id="g_retry",
            unit_ids=[u1.id, u2.id],
            decision="retry_on_timeout",
            ground_truth_conflict=True,
        ),
        UnitGroup(
            group_id="g_client",
            unit_ids=[u3.id, u4.id],
            decision="choose_http_client",
            ground_truth_conflict=False,
        ),
    ]

    before = evaluate_coherence(mem_store, groups)
    assert before.denominator == 2
    assert before.conflicting == 1
    assert before.compatible == 1
    assert before.conflict_rate == pytest.approx(0.5)
    assert before.detector_metrics is not None
    assert before.detector_metrics.precision == pytest.approx(1.0)
    assert before.detector_metrics.recall == pytest.approx(1.0)
    assert before.detector_metrics.f1 == pytest.approx(1.0)

    # Resolve the conflict with a recorded retirement of u2
    mem_store.update_unit(
        u2.model_copy(update={"status": "retired"}),
        operation="retire",
        reason="resolved retry conflict",
    )
    after = evaluate_coherence(mem_store, groups)
    assert after.conflicting == 0

    rev = audit_coherence_revision(before, after, mem_store)
    assert rev.before_conflicts == 1
    assert rev.after_conflicts == 0
    assert len(rev.resolved_traced) == 1
    assert len(rev.dropped_untraced) == 0


def test_coherence_revision_flags_untraced_drop(mem_store: SQLiteGraphStore):
    u1 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Action A"),
            conditions=Conditions(when="same state"),
        ),
    )
    u2 = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Action B"),
            conditions=Conditions(when="same state"),
        ),
    )
    rel = Relation(type="conflicts_with", src=u1.id, dst=u2.id, check="declared")
    mem_store.add_relation(rel)
    groups = [UnitGroup(group_id="g1", unit_ids=[u1.id, u2.id], decision="choose action")]

    before = evaluate_coherence(mem_store, groups)
    assert before.conflicting == 1

    # Silently remove the conflict relation without any recorded unit revision/retirement
    mem_store.remove_relation(rel.id)
    after = evaluate_coherence(mem_store, groups)
    assert after.conflicting == 0

    rev = audit_coherence_revision(before, after, mem_store)
    assert len(rev.resolved_traced) == 0
    assert len(rev.dropped_untraced) == 1
    assert rev.dropped_untraced[0].group_id == "g1"


# ---------------------------------------------------------------------------
# Facade: IntrinsicQualityEvaluator.evaluate & Markdown Report
# ---------------------------------------------------------------------------


def test_intrinsic_quality_evaluator_end_to_end(mem_store: SQLiteGraphStore):
    traj = Trajectory(
        task="Run pytest on billing service",
        steps=[Step(action="pytest", observation="ModuleNotFoundError: requests")],
        outcome="success",
    )
    mem_store.put_trajectory(traj)
    unit = _admit(
        mem_store,
        ExperienceUnit(
            guidance=Lesson(text="Install missing dependency requests before editing code."),
            conditions=Conditions(
                when="ModuleNotFoundError during pytest",
                items=[
                    Condition(
                        kind="tool",
                        statement="pip is available",
                        essential=True,
                        key="tool:pip",
                    )
                ],
            ),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0), role="supports")],
        ),
    )

    evaluator = IntrinsicQualityEvaluator(mem_store)
    reference = QualityReference(
        correctness={
            unit.id: [
                CorrectnessClaimSpec(
                    claim_id="c1",
                    text="Installing requests fixes import error",
                    tests=[ClaimTestCase(case_id="t1", expected_output=True, observed_output=True)],
                )
            ]
        },
        evidential_support={
            unit.id: [
                AuditedClaim(
                    claim_id="obs1",
                    text="ModuleNotFoundError for requests occurred.",
                    kind="observation",
                    target_entities=["requests"],
                )
            ]
        },
        actionability={
            unit.id: ActionabilitySpec(
                executor="agent",
                tools=["pip", "pytest"],
                decisions=[
                    RequiredDecision(
                        decision_id="d1",
                        description="Which package to install",
                        keywords=["requests"],
                    )
                ],
            )
        },
        applicability={
            unit.id: [
                LabeledContext(
                    context_id="ctx1",
                    task="Fix import error",
                    context=Context(tools=["pip"]),
                    reference_applies=True,
                ),
                LabeledContext(
                    context_id="ctx2",
                    task="Fix import error without pip",
                    context=Context(tools=["cargo"]),
                    reference_applies=False,
                ),
            ]
        },
        coverage=[
            RequirementSpec(
                requirement_id="req1",
                description="Resolve missing Python dependencies",
                weight=1.0,
                keywords=["dependency", "requests"],
            )
        ],
        validity=ValidityReference(known_invalid=[], required_valid=[unit.id]),
    )
    report = evaluator.evaluate(reference, coherence=True)

    assert report.correctness[unit.id].passed_rate == pytest.approx(1.0)
    assert report.evidential_support[unit.id].observations.supported_rate == pytest.approx(1.0)
    assert report.actionability[unit.id].answered_rate == pytest.approx(1.0)
    assert report.applicability[unit.id].wrongly_admitted_rate == pytest.approx(0.0)
    assert report.coverage is not None and report.coverage.weighted_coverage == pytest.approx(1.0)
    assert report.validity is not None and report.validity.selective_repair_success is True
    assert report.coherence is not None and report.coherence.conflicting == 0

    md = report.to_markdown()
    assert "Correctness" in md
    assert "Evidential Support" in md
    assert "Actionability" in md
    assert "Applicability" in md
    assert "Coverage" in md
    assert "Validity" in md
    assert "Coherence" in md
