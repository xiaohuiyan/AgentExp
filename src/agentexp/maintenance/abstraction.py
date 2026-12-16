"""Level abstraction: distill several level n units into one more abstract level n+1 unit.

Experience formed from trajectories (or read from documents, or imported) is level 1. A level
n+1 unit states a pattern that several level n units share, so that it holds beyond each one's
situation. Unlike a region replacement, abstraction rewrites nothing: the members stay
admitted and ``specializes`` their abstraction, so the library grows a hierarchy that every
level of can be retrieved.

A group to abstract is a connected set of admitted level n units without an active level n+1
parent (``similar_to``, ``variant_of``, ``alternative_to``, ``part_of``), of at least
``abstract_min_units`` units. Task families are not split: a pattern shared across families is
what abstraction looks for. The model may abstract several subsets of a group. A proposal is
kept only when checks that do not rely on the model's own account pass:

- it has at least two members, all from the group, each with a stated instantiation;
- the new unit passes the candidate checks (it cites its members' evidence as derived);
- its guidance is no longer than its members' together, and is not a near-duplicate of any
  one member (a copy of one member is not an abstraction).

The new unit then goes through admission like any candidate, with duplicates sought only at
its own level. A duplicate of an admitted level n+1 unit is absorbed into it, which becomes the
members' parent.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from pydantic import BaseModel

from agentexp.formation.base import ConditionOut, IntentOut
from agentexp.formation.checks import check_candidate
from agentexp.llm.base import LLMError, complete_json, embed
from agentexp.maintenance.checks import support_problems
from agentexp.maintenance.policy import MaintenanceDecision, MaintenancePlan
from agentexp.maintenance.regions import consolidated_provenance
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Relation,
    RelationType,
    default_title,
)
from agentexp.text import lexical_similarity

if TYPE_CHECKING:
    from agentexp.maintenance.maintainer import Maintainer

ACTIVE = ("candidate", "deferred", "admitted")
GROUP_TYPES: list[RelationType] = ["similar_to", "variant_of", "alternative_to", "part_of"]
FORMED_BY = "abstraction"


class _Abstraction(BaseModel):
    members: list[str]
    instances: dict[str, str] = {}
    title: str = ""
    goal: str = ""
    intent: IntentOut = None
    text: str
    analysis: str = ""
    decision_guide: str = ""
    when: str
    conditions: list[ConditionOut] = []


class _AbstractionOut(BaseModel):
    abstractions: list[_Abstraction] = []


_PROMPT = """These experience units are all at abstraction level {level}. Find subsets of two or
more units that share an underlying pattern, and state each pattern once as a more abstract
unit (level {next_level}) that holds beyond the situation of any single member. Keep only what
the members have in common; leave out the specifics that distinguish them (they stay in the
members). Do not copy one member, and do not list the members' guidance one after another.
Leave out units that share no pattern with the others; return no abstraction rather than a
forced one.

Units:
{units}

{help}

{title_help}

Return JSON with "abstractions": a list of {{"members": [ids of the units it abstracts],
"instances": {{member id: one sentence on how that member is a case of the pattern}},
"title", "intent" (subject, operation verb, decision_variable without the recommended value,
version 2), "goal" (concise functional objective or decision the pattern serves),
"text" (the abstract directive), "analysis" (the shared mechanism: why the pattern holds),
"decision_guide" (how to recognize a case and choose among branches), "when" (the general
situation it applies to), "conditions": [{{"kind", "statement", "essential", "key",
"excludes"}}] (only conditions every member shares)}}."""


def has_parent(m: Maintainer, unit: ExperienceUnit) -> bool:
    """Whether an active unit one level up abstracts this one."""
    for rel in m.store.relations(unit.id, types=["specializes"], direction="out"):
        parent = m.store.get_unit(rel.dst)
        if parent is not None and parent.level == unit.level + 1 and parent.status in ACTIVE:
            return True
    return False


def eligible(m: Maintainer, level: int) -> dict[str, ExperienceUnit]:
    return {
        u.id: u
        for u in m.store.list_units(status="admitted")
        if u.level == level and not has_parent(m, u)
    }


def find_groups(m: Maintainer, level: int, exclude: set[str] = frozenset()) -> list[list[str]]:
    """Connected sets of admitted level ``level`` units without a parent, large enough to
    abstract."""
    units = {i: u for i, u in eligible(m, level).items() if i not in exclude}
    seen: set[str] = set()
    groups: list[list[str]] = []
    for start in sorted(units):
        if start in seen:
            continue
        component, frontier = {start}, [start]
        while frontier:
            current = frontier.pop()
            for rel in m.store.relations(current, types=GROUP_TYPES, direction="both"):
                other = rel.dst if rel.src == current else rel.src
                if other in units and other not in component:
                    component.add(other)
                    frontier.append(other)
        seen |= component
        if len(component) >= m.policy.abstract_min_units:
            groups.append(sorted(component))
    return groups


def propose(
    m: Maintainer, units: Sequence[ExperienceUnit]
) -> tuple[list[MaintenanceDecision], list[str]]:
    """Decisions that write and admit the abstractions of ``units`` that pass the checks,
    and notes on those that do not."""
    if m.llm is None:
        return [], ["no model to propose an abstraction"]
    levels = {u.level for u in units}
    if len(levels) != 1:
        return [], [f"units of different levels {sorted(levels)} cannot be abstracted together"]
    level = levels.pop()
    if len(units) < 2:
        return [], ["an abstraction needs at least two units"]
    from agentexp.formation.base import CONDITION_KEY_HELP, TITLE_HELP, language_help

    prompt = _PROMPT.format(
        level=level,
        next_level=level + 1,
        units=_render(units),
        help=CONDITION_KEY_HELP,
        title_help=TITLE_HELP,
    )
    try:
        out = complete_json(m.llm, f"{prompt}\n\n{language_help(m.language)}", _AbstractionOut)
    except LLMError:
        out = None
    if out is None:
        return [], ["the model gave no usable abstraction"]
    by_id = {u.id: u for u in units}
    decisions: list[MaintenanceDecision] = []
    notes: list[str] = []
    used: set[str] = set()
    for proposed in out.abstractions:
        members = list(dict.fromkeys(proposed.members))
        problem = _check_members(members, proposed, by_id, used)
        if problem is None:
            sources = [by_id[i] for i in members]
            unit = _build(m, sources, proposed)
            problem = _check_unit(m, unit, sources)
        if problem is not None:
            notes.append(f"abstraction of {', '.join(members) or 'no units'} not kept: {problem}")
            continue
        used |= set(members)
        admission = m._admission(unit)
        target = admission.target_id if admission.operation == "absorb" else None
        decisions.append(
            MaintenanceDecision(
                operation="abstract",
                unit_id=unit.id,
                check_level="support",
                reason=f"abstracts {len(members)} level {level} units",
                target_id=target,
                unit=unit,
                patch={"members": members},
            )
        )
        if target is None:
            decisions.append(admission)
    return decisions, notes


def _render(units: Sequence[ExperienceUnit]) -> str:
    lines = []
    for u in units:
        goal = u.intent.text() if u.intent else u.goal
        goal_line = f"\n  goal: {goal}" if goal else ""
        conditions = "; ".join(c.describe() for c in u.conditions.items)
        lines.append(
            f"- id {u.id}{goal_line}\n  guidance: {u.guidance_text()}\n"
            f"  when: {u.conditions.when}\n  conditions: {conditions or '-'}"
        )
    return "\n".join(lines)


def _check_members(
    members: list[str],
    proposed: _Abstraction,
    by_id: dict[str, ExperienceUnit],
    used: set[str],
) -> str | None:
    if len(members) < 2:
        return "an abstraction needs at least two members"
    unknown = [i for i in members if i not in by_id]
    if unknown:
        return f"members outside the group: {', '.join(unknown)}"
    taken = [i for i in members if i in used]
    if taken:
        return f"members already abstracted in this pass: {', '.join(taken)}"
    missing = [i for i in members if not proposed.instances.get(i, "").strip()]
    if missing:
        return f"no stated instantiation for {', '.join(missing)}"
    return None


def _build(
    m: Maintainer, sources: list[ExperienceUnit], proposed: _Abstraction
) -> ExperienceUnit:
    evidence: list[EvidenceRef] = []
    seen = set()
    for u in sources:
        for e in u.evidence:
            if e.role != "supports" or (e.trajectory_id, e.step_span) in seen:
                continue
            seen.add((e.trajectory_id, e.step_span))
            evidence.append(e.model_copy(update={"derived": True}))
    carrier = Lesson(
        text=proposed.text, analysis=proposed.analysis, decision_guide=proposed.decision_guide
    )
    projects = {u.project for u in sources}
    families = {u.task_family for u in sources}
    prov = consolidated_provenance(m.store, sources, evidence)
    return ExperienceUnit(
        title=proposed.title,
        goal=proposed.goal.strip() or proposed.title.strip() or default_title(carrier),
        intent=proposed.intent,
        guidance=carrier,
        conditions=Conditions(
            when=proposed.when, items=[c.to_condition() for c in proposed.conditions]
        ),
        evidence=evidence,
        level=sources[0].level + 1,
        formed_by=FORMED_BY,
        # Members of one family or project keep the abstraction there; otherwise it is general.
        task_family=families.pop() if len(families) == 1 else None,
        project=projects.pop() if len(projects) == 1 else None,
        producers=sorted({p for u in sources for p in u.producers}),
        **prov,
    )


def _check_unit(
    m: Maintainer, unit: ExperienceUnit, sources: list[ExperienceUnit]
) -> str | None:
    trajectories = {
        e.trajectory_id: t
        for e in unit.evidence
        if (t := m.store.get_trajectory(e.trajectory_id)) is not None
    }
    problems = check_candidate(unit, trajectories) + support_problems(m.store, unit)
    if problems:
        return "; ".join(problems)
    if len(unit.guidance_text()) > sum(len(u.guidance_text()) for u in sources):
        return "longer than its members together"
    copied = _copy_of(m, unit, sources)
    if copied is not None:
        return f"a near-duplicate of member {copied}, not an abstraction"
    return None


def _copy_of(
    m: Maintainer, unit: ExperienceUnit, sources: list[ExperienceUnit]
) -> str | None:
    threshold = m.policy.duplicate_threshold
    directive = _directive(unit)
    for u in sources:  # a copied directive is a copy whatever explanation surrounds it
        if lexical_similarity(directive, _directive(u)) >= threshold:
            return u.id
    if m.embedder is not None:
        from agentexp.maintenance.maintainer import _unit_vector

        vector = _unit_vector(embed(m.embedder, [unit.guidance_text()])[0])
        for u in sources:
            other = m._guidance_vector(u.id)
            if other is not None and float(np.dot(vector, other)) >= threshold:
                return u.id
        return None
    text = unit.guidance_text(decision_guide=False)
    for u in sources:
        if lexical_similarity(text, u.guidance_text(decision_guide=False)) >= threshold:
            return u.id
    return None


def _directive(unit: ExperienceUnit) -> str:
    g = unit.guidance
    if isinstance(g, Lesson):
        return g.text
    return unit.guidance_text(decision_guide=False)


def sweep(m: Maintainer, plan: MaintenancePlan, touched: set[str]) -> None:
    """Abstract every level in turn, up to ``abstract_max_level``, while groups remain."""
    for level in range(1, m.policy.abstract_max_level):
        groups = find_groups(m, level, exclude=touched)
        if not groups:
            break
        for ids in groups:
            units = [u for i in ids if (u := m.store.get_unit(i)) is not None]
            decisions, notes = propose(m, units)
            plan.decisions.extend(decisions)
            plan.notes.extend(notes)


def apply(m: Maintainer, d: MaintenanceDecision) -> None:
    """Write the abstraction as a candidate (admission follows as its own decision), or
    absorb it into the level n+1 unit it duplicates; either way the members specialize it."""
    unit = d.unit
    if unit is None:
        raise ValueError("an abstract decision carries its unit")
    members = (d.patch or {}).get("members", [])
    reason = f"abstracted from {', '.join(members)}"
    if d.target_id is not None:
        from agentexp.maintenance.maintainer import _absorb

        target = m._unit(d.target_id)
        updated = m._write(_absorb(target, unit), "absorb", d.check_level, reason)
        if updated.status == "admitted" and len(updated.evidence) != len(target.evidence):
            from agentexp.organization import index_unit, link_provenance

            index_unit(m.store, m.embedder, updated)
            link_provenance(m.store, updated)
        parent = target.id
    else:
        m._write(unit, "abstract", d.check_level, reason)
        parent = unit.id
    for member in members:
        m.store.add_relation(
            Relation(type="specializes", src=member, dst=parent, check="declared")
        )
