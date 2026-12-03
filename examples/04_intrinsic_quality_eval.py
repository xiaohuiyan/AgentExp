"""End-to-end example of Section 7.2 / Table 17 Intrinsic Experience Quality evaluation.

Demonstrates all seven audit questions (4 unit-level + 3 repository-level) on an in-memory
ExperienceLibrary without requiring external API keys.
"""

from __future__ import annotations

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
)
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


def main() -> None:
    store = SQLiteGraphStore(":memory:")

    # 1. Record a source trajectory
    traj = Trajectory(
        task="Resolve timeout on product search API",
        steps=[
            Step(
                action="GET /api/search?q=laptop",
                observation="504 Gateway Timeout",
                error="TimeoutError",
            ),
            Step(
                action="retry GET /api/search?q=laptop after 1s",
                observation="200 OK (18 results)",
            ),
        ],
        outcome="success",
    )
    store.put_trajectory(traj)

    # 2. Populate admitted units (including one invalid unit to be retired)
    retry_unit = ExperienceUnit(
        guidance=Procedure(
            name="retry_read_only_timeout",
            steps=[
                "Confirm the request is read-only (GET) and not a payment submission.",
                "Wait 1 second and retry the request once.",
            ],
        ),
        conditions=Conditions(
            when="read-only search request times out with 504",
            items=[
                Condition(
                    kind="environment",
                    statement="request is read-only",
                    essential=True,
                    key="fact:is_read_only=True",
                )
            ],
        ),
        evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 1), role="supports")],
        status="admitted",
        task_family="web_api",
    )
    store.put_unit(retry_unit, operation="admit", reason="verified on search timeout")

    stale_unit = ExperienceUnit(
        guidance=Lesson(text="Retry any timed-out request immediately, including payments."),
        conditions=Conditions(when="any HTTP request times out"),
        status="admitted",
        task_family="web_api",
    )
    store.put_unit(stale_unit, operation="admit", reason="legacy rule")
    store.add_relation(
        Relation(
            type="contradicts",
            src=retry_unit.id,
            dst=stale_unit.id,
            check="declared",
            note="retry policy on payment timeout",
        )
    )

    evaluator = IntrinsicQualityEvaluator(store)

    # Snapshot coherence before retiring the stale conflicting unit
    before_groups = [
        UnitGroup(
            group_id="retry_policy_conflict",
            unit_ids=[retry_unit.id, stale_unit.id],
            decision="whether to retry timed-out payment requests",
            ground_truth_conflict=True,
        )
    ]
    before_coherence = evaluator.coherence(before_groups)

    # Fix validity & coherence by retiring the unsafe stale unit
    store.update_unit(
        stale_unit.model_copy(update={"status": "retired"}),
        operation="retire",
        reason="unsafe on payment endpoints",
    )
    after_groups = [
        UnitGroup(
            group_id="retry_policy_conflict",
            unit_ids=[retry_unit.id, stale_unit.id],
            decision="whether to retry timed-out payment requests",
            ground_truth_conflict=False,
        )
    ]

    # Run all 7 Table 17 intrinsic quality audits
    reference = QualityReference(
        correctness={
            retry_unit.id: [
                CorrectnessClaimSpec(
                    claim_id="c_retry_get",
                    text="Retrying a timed-out GET request succeeds",
                    tests=[
                        ClaimTestCase(case_id="get_1", expected_output=200, observed_output=200),
                        ClaimTestCase(case_id="get_2", expected_output=200, observed_output=200),
                    ],
                ),
                CorrectnessClaimSpec(
                    claim_id="c_skip_post",
                    text="Does not retry non-idempotent POST payment",
                    tests=[
                        ClaimTestCase(
                            case_id="post_1",
                            prerequisites_held=False,
                            expected_output="no_retry",
                            observed_output="error",
                        )
                    ],
                ),
            ]
        },
        evidential_support={
            retry_unit.id: [
                AuditedClaim(
                    claim_id="obs_504",
                    text="Search GET request failed with 504 Gateway Timeout and succeeded on retry.",
                    kind="observation",
                    target_entities=["504", "GET /api/search"],
                ),
                AuditedClaim(
                    claim_id="inf_payment",
                    text="Do not retry payment submissions.",
                    kind="inferred",
                ),
            ]
        },
        actionability={
            retry_unit.id: ActionabilitySpec(
                executor="agent-v1",
                tools=["http_client"],
                permitted_sources={"http_docs": "504 indicates transient gateway timeout."},
                decisions=[
                    RequiredDecision(
                        decision_id="d_method",
                        description="Which HTTP methods are safe to retry",
                        keywords=["read-only", "GET"],
                    ),
                    RequiredDecision(
                        decision_id="d_backoff",
                        description="How long to wait before retrying",
                        keywords=["1 second"],
                    ),
                    RequiredDecision(
                        decision_id="d_max_budget",
                        description="What alert to fire if the retry also fails",
                        keywords=["alert", "pager"],
                    ),
                ],
            )
        },
        applicability={
            retry_unit.id: [
                LabeledContext(
                    context_id="search_timeout",
                    task="Search page 504",
                    context=Context(facts={"is_read_only": True}),
                    reference_applies=True,
                    pair_id="pair_1",
                    pair_kind="decisive_flip",
                ),
                LabeledContext(
                    context_id="payment_timeout",
                    task="Checkout payment 504",
                    context=Context(facts={"is_read_only": False}),
                    reference_applies=False,
                    pair_id="pair_1",
                    pair_kind="decisive_flip",
                ),
            ]
        },
        coverage=[
            RequirementSpec(
                requirement_id="req_timeout",
                description="Recover from transient search API timeouts",
                weight=2.0,
                necessary_conditions=["read-only"],
                keywords=["retry", "read-only"],
            ),
            RequirementSpec(
                requirement_id="req_auth",
                description="Refresh expired OAuth tokens",
                weight=1.0,
                keywords=["OAuth", "token"],
            ),
        ],
        validity=ValidityReference(
            known_invalid=[stale_unit.id],
            required_valid=[retry_unit.id],
        ),
        coherence=after_groups,
    )
    report = evaluator.evaluate(reference, before_coherence=before_coherence)

    print(report.to_markdown())
    store.close()


if __name__ == "__main__":
    main()
