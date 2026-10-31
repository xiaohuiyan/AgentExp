"""Maintenance implements Update(R_k, E_k, T_k): admit candidates, consolidate repeated units,
refine units that new evidence contradicts, and retire units that no longer pay off.

``plan()`` decides; ``apply()`` writes, inside one transaction, with a versioned history
record per change. ``maintain(dry_run=True)`` returns the plan without applying it.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel

from agentexp.formation.base import ConditionOut
from agentexp.llm.base import LLM, Embedder, complete_json
from agentexp.maintenance.checks import (
    Comparison,
    Runner,
    compare,
    judge_support,
    support_problems,
)
from agentexp.maintenance.policy import (
    MaintenanceDecision,
    MaintenancePlan,
    MaintenancePolicy,
)
from agentexp.model import (
    CheckLevel,
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Relation,
)
from agentexp.organization import index_unit, link_provenance, link_similar
from agentexp.store.base import GraphStore
from agentexp.utilization.adaptation import DirectUse, SituatedGuidance
from agentexp.utilization.context import Context, Query
from agentexp.utilization.retrieval import Retriever
from agentexp.utilization.selection import Selected, Selection, Selector
from agentexp.utilization.usage import utility

_DEPENDENT_TYPES = ["part_of", "specializes", "variant_of", "requires", "implemented_by"]


class _Discard(Exception):
    """Raised to roll back a trial write while keeping its result."""


class _RefineOut(BaseModel):
    verdict: Literal["contradicts", "unrelated", "unclear"]
    reason: str = ""
    when: str | None = None
    add_conditions: list[ConditionOut] = []
    revised_text: str | None = None


_REFINE_PROMPT = """An agent applied this experience and the episode failed.

Guidance: {guidance}
Applies when: {when}
Conditions: {conditions}

Failed episode:
{trajectory}

Does the failure contradict the guidance under its stated conditions? Answer "contradicts" only
if the episode shows the guidance was wrong or applied outside a condition it should have
stated; "unrelated" if the failure had another cause; "unclear" otherwise. If it contradicts,
prefer narrowing the conditions (a new "when" and added conditions) over rewriting the guidance;
give revised_text only if the guidance itself was wrong."""


class Maintainer:
    def __init__(
        self,
        store: GraphStore,
        embedder: Embedder,
        *,
        llm: LLM | None = None,
        policy: MaintenancePolicy | None = None,
        runner: Runner | None = None,
        retriever_options: dict[str, Any] | None = None,
        selector_options: dict[str, Any] | None = None,
    ) -> None:
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.policy = policy or MaintenancePolicy()
        self.runner = runner
        self.retriever_options = retriever_options or {}
        self.selector_options = selector_options or {}

    # --- entry points ---------------------------------------------------------------------

    def maintain(
        self, candidates: Sequence[ExperienceUnit] | None = None, *, dry_run: bool = False
    ) -> MaintenancePlan:
        plan = self.plan(candidates)
        return plan if dry_run else self.apply(plan)

    def plan(self, candidates: Sequence[ExperienceUnit] | None = None) -> MaintenancePlan:
        if candidates is None:
            candidates = self.store.list_units(status=["candidate", "deferred"])
        plan = MaintenancePlan(decisions=[self._admission(u) for u in candidates])
        if self.policy.review_failures:
            self._review_failures(plan)
        if self.policy.consolidate:
            self._consolidation(plan)
        self._retirement(plan)
        return plan

    def apply(self, plan: MaintenancePlan) -> MaintenancePlan:
        with self.store.transaction():
            for decision in plan.decisions:
                getattr(self, f"_apply_{decision.operation}")(decision)
            for usage_id in plan.reviewed_usage:
                event = self.store.get_usage(usage_id)
                if event is not None:
                    self.store.put_usage(event.model_copy(update={"reviewed": True}))
        return plan.model_copy(update={"applied": True})

    def retire(self, unit_id: str, reason: str) -> ExperienceUnit:
        decision = MaintenanceDecision(operation="retire", unit_id=unit_id, reason=reason)
        with self.store.transaction():
            self._apply_retire(decision)
        return self.store.get_unit(unit_id)

    def rollback(self, unit_id: str, version: int) -> ExperienceUnit:
        """Restore the unit as it was at ``version``, recorded as a new version."""
        records = [h for h in self.store.history(unit_id) if h.version == version]
        if not records:
            raise ValueError(f"unit {unit_id} has no version {version}")
        restored = ExperienceUnit.model_validate(records[-1].snapshot)
        with self.store.transaction():
            unit = self.store.update_unit(
                restored, operation="rollback", reason=f"rolled back to version {version}"
            )
            if unit.status == "admitted":
                index_unit(self.store, self.embedder, unit)
        return unit

    # --- admission ------------------------------------------------------------------------

    def _admission(self, unit: ExperienceUnit) -> MaintenanceDecision:
        def decide(op: str, level: CheckLevel, reason: str, target: str | None = None):
            return MaintenanceDecision(
                operation=op,
                unit_id=unit.id,
                check_level=level,
                reason=reason,
                target_id=target,
                unit=unit,
            )

        problems = support_problems(self.store, unit)
        if problems:
            return decide("reject", "support", "; ".join(problems))
        duplicate = self._duplicate_of(unit)
        if duplicate is not None:
            return decide("absorb", "support", f"duplicate of {duplicate.id}", duplicate.id)
        authored = unit.origin == "human_authored"
        if authored and not self.policy.admit_authored:
            return decide("defer", "none", "authored skills wait for review")
        if (
            self.policy.defer_self_labeled
            and not authored
            and unit.reliability.label_source == "self"
        ):
            return decide("defer", "support", "the outcome label is only self-assessed")

        level: CheckLevel = "none" if authored else "support"
        reason = (
            "authored skill: admitted on its stated conditions"
            if authored
            else "cited trajectory segments exist"
        )
        if self.llm is not None and self.policy.judge_support and unit.evidence:
            supported, why = judge_support(self.llm, self.store, unit)
            if not supported:
                return decide("reject", "support", f"evidence does not support it: {why}")
            reason = why
        if self.runner is not None and self.policy.paired_tasks:
            result = self._paired(unit)
            if result.gain <= self.policy.min_gain:
                return decide("reject", "paired", f"{result.describe()}: no gain")
            level, reason = "paired", result.describe()
        if self.runner is not None and self.policy.collection_tasks:
            result = self._collection(unit)
            if result.gain <= self.policy.min_gain:
                return decide("reject", "collection", f"{result.describe()}: no gain")
            level, reason = "collection", result.describe()
        return decide("admit", level, reason)

    def _duplicate_of(self, unit: ExperienceUnit) -> ExperienceUnit | None:
        vector = _unit_vector(self.embedder.embed([unit.guidance_text()])[0])
        for other_id, _ in self.store.search_vectors(vector.tolist(), limit=10):
            other = self.store.get_unit(other_id)
            if other is None or other.id == unit.id or other.status != "admitted":
                continue
            if other.form != unit.form or not _same_conditions(unit, other):
                continue
            other_vector = self._guidance_vector(other_id)
            if other_vector is not None and float(vector @ other_vector) >= (
                self.policy.duplicate_threshold
            ):
                return other
        return None

    def _guidance_vector(self, unit_id: str) -> np.ndarray | None:
        for key in self.store.keys(unit_id):
            if key.kind == "guidance" and key.vector:
                return _unit_vector(key.vector)
        return None

    def _paired(self, unit: ExperienceUnit) -> Comparison:
        def with_unit(task: str) -> SituatedGuidance:
            item = Selected(
                unit=unit, score=1.0, source="paired check", checks=[], open_checks=[], utility=0.5
            )
            return DirectUse().adapt(
                Selection(decision="use", items=[item]), Query(task=task), Context()
            )

        return compare("paired", self.runner, self.policy.paired_tasks, with_unit, lambda t: None)

    def _collection(self, unit: ExperienceUnit) -> Comparison:
        try:
            with self.store.transaction():  # trial indexing, always rolled back
                if self.store.get_unit(unit.id) is None:
                    self.store.put_unit(unit)
                index_unit(self.store, self.embedder, unit)
                result = compare(
                    "collection",
                    self.runner,
                    self.policy.collection_tasks,
                    lambda t: self._consult(t, include=[unit.id]),
                    lambda t: self._consult(t, exclude=[unit.id]),
                )
                raise _Discard(result)
        except _Discard as discarded:
            return discarded.args[0]

    def _consult(self, task: str, include=(), exclude=()) -> SituatedGuidance:
        query = Query(task=task)
        retriever = Retriever(
            self.store, self.embedder, include=include, exclude=exclude, **self.retriever_options
        )
        selection = Selector(self.store, **self.selector_options).select(
            retriever.retrieve(query), Context(), query
        )
        return DirectUse().adapt(selection, query, Context())

    # --- refinement -----------------------------------------------------------------------

    def _review_failures(self, plan: MaintenancePlan) -> None:
        touched = {d.unit_id for d in plan.decisions}
        for event in self.store.list_usage():
            if event.reviewed or event.outcome != "failure" or not event.applied:
                continue
            plan.reviewed_usage.append(event.id)
            trajectory = (
                self.store.get_trajectory(event.trajectory_id) if event.trajectory_id else None
            )
            for unit_id in event.applied:
                unit = self.store.get_unit(unit_id)
                if unit is None or unit.status != "admitted" or unit_id in touched:
                    continue
                touched.add(unit_id)
                decision = self._refinement(unit, trajectory)
                if decision is not None:
                    plan.decisions.append(decision)

    def _refinement(self, unit: ExperienceUnit, trajectory) -> MaintenanceDecision | None:
        flag = MaintenanceDecision(
            operation="flag",
            unit_id=unit.id,
            reason="applied in a failed episode; needs review",
            patch={"flag": "review:failed_after_use"},
        )
        protected = unit.origin == "human_authored" and self.policy.protect_authored
        if self.llm is None or trajectory is None or protected:
            return flag
        prompt = _REFINE_PROMPT.format(
            guidance=unit.guidance_text(),
            when=unit.conditions.when,
            conditions="; ".join(c.statement for c in unit.conditions.items) or "-",
            trajectory=trajectory.render(),
        )
        out = complete_json(self.llm, prompt, _RefineOut)
        if out is None or out.verdict == "unclear":
            return flag
        if out.verdict == "unrelated":
            return None
        return MaintenanceDecision(
            operation="refine",
            unit_id=unit.id,
            check_level="support",
            reason=out.reason or "contradicted by a failed episode",
            patch={
                "when": out.when,
                "add_conditions": [c.model_dump() for c in out.add_conditions],
                "revised_text": out.revised_text,
                "evidence": EvidenceRef(trajectory_id=trajectory.id, role="contradicts").model_dump(
                    mode="json"
                ),
            },
        )

    # --- consolidation and retirement -----------------------------------------------------

    def _consolidation(self, plan: MaintenancePlan) -> None:
        touched = {d.unit_id for d in plan.decisions} | {d.target_id for d in plan.decisions}
        for unit in self.store.list_units(status="admitted"):
            for rel in self.store.relations(unit.id, types=["similar_to"], direction="both"):
                other_id = rel.dst if rel.src == unit.id else rel.src
                other = self.store.get_unit(other_id)
                if other is None or other.status != "admitted":
                    continue
                if {unit.id, other.id} & touched or not _same_conditions(unit, other):
                    continue
                survivor, loser = sorted(
                    (unit, other),
                    key=lambda u: (u.origin != "human_authored", -u.reliability.mean, u.created_at),
                )
                plan.decisions.append(
                    MaintenanceDecision(
                        operation="merge",
                        unit_id=loser.id,
                        check_level="support",
                        reason=f"same guidance and conditions as {survivor.id}",
                        target_id=survivor.id,
                    )
                )
                touched |= {loser.id, survivor.id}

    def _retirement(self, plan: MaintenancePlan) -> None:
        touched = {d.unit_id for d in plan.decisions} | {d.target_id for d in plan.decisions}
        for unit in self.store.list_units(status="admitted"):
            if unit.id in touched:
                continue
            r = unit.reliability
            reason = None
            if r.observations >= self.policy.min_observations and r.mean < self.policy.retire_below:
                reason = f"reliability {r.mean:.2f} after {r.observations:g} observations"
            else:
                u = utility(self.store, unit.id)
                if u.observations >= self.policy.min_applied and u.mean < self.policy.min_utility:
                    reason = f"utility {u.mean:.2f} over {u.observations:g} applications"
            if reason:
                plan.decisions.append(
                    MaintenanceDecision(
                        operation="retire",
                        unit_id=unit.id,
                        check_level=r.check_level,
                        reason=reason,
                    )
                )

    # --- applying decisions ---------------------------------------------------------------

    def _write(
        self, unit: ExperienceUnit, operation: str, level: CheckLevel, reason: str
    ) -> ExperienceUnit:
        if self.store.get_unit(unit.id) is None:
            return self.store.put_unit(unit, operation=operation, check_level=level, reason=reason)
        return self.store.update_unit(unit, operation=operation, check_level=level, reason=reason)

    def _current(self, decision: MaintenanceDecision) -> ExperienceUnit:
        return self.store.get_unit(decision.unit_id) or decision.unit

    def _set_status(self, d: MaintenanceDecision, status: str, operation: str) -> ExperienceUnit:
        unit = self._current(d)
        reliability = unit.reliability.model_copy(update={"check_level": d.check_level})
        updated = unit.model_copy(update={"status": status, "reliability": reliability})
        return self._write(updated, operation, d.check_level, d.reason)

    def _apply_admit(self, d: MaintenanceDecision) -> None:
        unit = self._set_status(d, "admitted", "admit")
        index_unit(self.store, self.embedder, unit)
        link_provenance(self.store, unit)
        link_similar(self.store, unit)

    def _apply_defer(self, d: MaintenanceDecision) -> None:
        self._set_status(d, "deferred", "defer")

    def _apply_reject(self, d: MaintenanceDecision) -> None:
        self._set_status(d, "rejected", "reject")

    def _apply_absorb(self, d: MaintenanceDecision) -> None:
        unit = self._current(d)
        target = self.store.get_unit(d.target_id)
        self._write(_absorb(target, unit), "absorb", d.check_level, f"absorbed {unit.id}")
        self._set_status(d, "rejected", "reject")
        self.store.add_relation(
            Relation(type="merged_into", src=unit.id, dst=target.id, check="similarity")
        )

    def _apply_merge(self, d: MaintenanceDecision) -> None:
        loser = self.store.get_unit(d.unit_id)
        survivor = self.store.get_unit(d.target_id)
        self._write(_absorb(survivor, loser), "merge", d.check_level, f"merged {loser.id}")
        self._set_status(d, "retired", "merge")
        self.store.add_relation(
            Relation(type="merged_into", src=loser.id, dst=survivor.id, check="similarity")
        )

    def _apply_refine(self, d: MaintenanceDecision) -> None:
        unit = self.store.get_unit(d.unit_id)
        patch = d.patch or {}
        items = list(unit.conditions.items) + [Condition(**c) for c in patch["add_conditions"]]
        guidance = unit.guidance
        if patch.get("revised_text") and isinstance(guidance, Lesson):
            guidance = Lesson(text=patch["revised_text"])
        refined = unit.model_copy(
            update={
                "guidance": guidance,
                "conditions": Conditions(
                    when=patch.get("when") or unit.conditions.when, items=items
                ),
                "evidence": [*unit.evidence, EvidenceRef(**patch["evidence"])],
                "reliability": unit.reliability.observe(supports=False),
            }
        )
        refined = self._write(refined, "refine", d.check_level, d.reason)
        index_unit(self.store, self.embedder, refined)
        self._flag_dependents(unit.id, f"review:depends_on_revised:{unit.id}")

    def _apply_retire(self, d: MaintenanceDecision) -> None:
        unit = self.store.get_unit(d.unit_id)
        self._write(
            unit.model_copy(update={"status": "retired"}), "retire", d.check_level, d.reason
        )
        self._flag_dependents(unit.id, f"review:depends_on_retired:{unit.id}")

    def _apply_flag(self, d: MaintenanceDecision) -> None:
        self._add_flag(d.unit_id, (d.patch or {}).get("flag", "review"), d.reason)

    def _add_flag(self, unit_id: str, flag: str, reason: str) -> None:
        unit = self.store.get_unit(unit_id)
        if unit is not None and flag not in unit.flags:
            self._write(
                unit.model_copy(update={"flags": [*unit.flags, flag]}), "flag", "none", reason
            )

    def _flag_dependents(self, unit_id: str, flag: str) -> None:
        """Units built on a revised or retired unit may carry its error forward."""
        for rel in self.store.relations(unit_id, types=_DEPENDENT_TYPES, direction="in"):
            self._add_flag(rel.src, flag, f"depends on {unit_id}")


def _absorb(target: ExperienceUnit, source: ExperienceUnit) -> ExperienceUnit:
    """Add the source's new evidence to the target; each newly cited trajectory counts once."""
    seen = {(e.trajectory_id, e.step_span, e.role) for e in target.evidence}
    new = [e for e in source.evidence if (e.trajectory_id, e.step_span, e.role) not in seen]
    known = {e.trajectory_id for e in target.evidence}
    fresh = {e.trajectory_id for e in new if e.role == "supports"} - known
    reliability = target.reliability.model_copy(
        update={"alpha": target.reliability.alpha + len(fresh)}
    )
    return target.model_copy(
        update={"evidence": [*target.evidence, *new], "reliability": reliability}
    )


_PUNCT = re.compile(r"[^\w\s]")


def _normalize(text: str) -> str:
    return " ".join(_PUNCT.sub(" ", text.lower()).split())


def _same_conditions(a: ExperienceUnit, b: ExperienceUnit) -> bool:
    def items(u: ExperienceUnit) -> set[tuple[str, str]]:
        return {(c.kind, c.key or _normalize(c.statement)) for c in u.conditions.items}

    return _normalize(a.conditions.when) == _normalize(b.conditions.when) and items(a) == items(b)


def _unit_vector(values) -> np.ndarray:
    v = np.asarray(values, dtype=np.float64)
    norm = np.linalg.norm(v)
    return v / norm if norm else v
