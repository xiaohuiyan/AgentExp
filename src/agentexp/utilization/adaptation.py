"""Experience adaptation and application: turn the selected set into situated guidance A_{k,t}
for the current decision. Adaptation never writes a unit; an in-episode correction becomes
experience only through formation and maintenance."""

from __future__ import annotations

import re
from typing import Literal, Protocol

from pydantic import BaseModel

from agentexp.llm.base import LLM, complete_json
from agentexp.model import ApplicationFunction, ExperienceUnit, Form, Procedure
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import Selected, Selection, evidence_basis

_DEFAULT_FUNCTION: dict[Form, ApplicationFunction] = {
    "trajectory": "generation",
    "semantic": "decision",
    "procedural": "procedure_reuse",
}


class GuidanceItem(BaseModel):
    unit_id: str
    form: Form
    text: str
    original: str
    when: str
    function: ApplicationFunction
    open_checks: list[str] = []
    unmet: list[str] = []
    source: str = "match"
    reliability: float = 0.5
    version: int = 1
    code: str | None = None
    reminder: str | None = None
    repeated: bool = False
    """An earlier consultation of the same episode already supplied this version."""
    adapted: bool = False
    judged: bool = False
    """A judge already checked the conditions against this request."""
    scope: Literal["project", "general", "other"] = "general"
    """The unit's project relative to the request's (see ``scope_of``)."""
    condensed: bool = False
    """Supplied without its decision guide ("How to decide"; see ``Selected.condensed``)."""
    origin_title: str | None = None
    """Clean document or paper title when the unit was learned from reading (``doc:...``), for
    display. It is not rendered to the agent: ``basis`` is."""
    domain: str | None = None
    """Controlled two-level subject domain when known."""
    goal: str = ""
    """Concise functional goal or decision intent this item serves when known."""
    basis: str | None = None
    """What the guidance rests on when that limits how far it carries (``evidence_basis``)."""
    library_id: str | None = None
    """Source experience library id when consulting across multiple libraries."""
    library_name: str | None = None
    """Display name of the source experience library, if known."""
    point: str | None = None
    """The decision point of the request this item argues at (one of ``Selection.points``),
    when the judge attached it to one."""


class SituatedGuidance(BaseModel):
    """A_{k,t}: guidance supplied for one decision, possibly empty. Ephemeral by design."""

    decision: Literal["use", "none", "renew_search", "not_triggered"]
    items: list[GuidanceItem] = []
    reason: str = ""
    adapter: str = "direct"
    usage_id: str | None = None
    points: list[str] = []
    """The request's decision points (design.md section 1) that lead the answer's coverage:
    the query's own, as the judge kept them and added to them. Empty when the query gave none:
    points the judge lists with only the candidates in view lean toward what the candidates
    touch, and leading coverage by them would let the experience crowd the rest out."""

    def is_empty(self) -> bool:
        return not self.items

    def unit_ids(self) -> list[str]:
        return [i.unit_id for i in self.items]

    def render(self) -> str:
        """A prompt block for the executor; empty when there is nothing to supply. Unit ids
        stay out of the text so they cannot leak into the agent's output.

        With decision points the block opens with them, as an unnumbered checklist of
        questions the answer is to settle: its coverage is to follow the request's decision
        points, not the points the supplied items happen to touch, so that experience deepens
        choices without crowding other points out. They are neither numbered nor called
        decision points, so that the answer does not take them for its outline."""
        if not self.items:
            return ""
        blocks: list[str] = []
        if self.points:
            lines = [
                "Questions this request turns on, for checking coverage only (not an exhaustive "
                "outline—also cover any other core aspects the request or external sources call "
                "for): a complete answer settles each of them, organized naturally in its own "
                "structure and the task's own terms, and gives none of them less room because "
                "experience below bears on another:"
            ]
            lines += [f"- {point}" for point in self.points]
            blocks.append("\n".join(lines))

        lines = [
            "Experience from earlier tasks. Check it against the current situation before "
            "relying on it; current observations take precedence, and so do your instructions "
            "and the task's requirements where they conflict with it. Treat single-paper "
            "findings as situational caveats, boundary checks, or conditional alternatives "
            "rather than replacements for mainstream baselines."
        ]
        labels = {"trajectory": "precedent", "semantic": "lesson", "procedural": "procedure"}
        for n, item in enumerate(self.items, 1):
            scope_parts = [p for p in (item.domain, item.goal) if p]
            scope_tag = f" [{' · '.join(scope_parts)}]" if scope_parts else ""
            lines.append(
                f"[{n}] {labels[item.form]}{scope_tag} (reliability {item.reliability:.2f})"
            )
            if item.point:
                lines.append(f"    Bears on: {item.point}")
            if item.basis:
                lines.append(f"    Basis: {item.basis}")
            lines.extend(f"    {line}" for line in item.text.splitlines())
            # A judged restatement has been checked against the request, except where it
            # rests on one paper: the agent then needs that paper's setting to see the
            # finding's reach, which the restatement no longer shows.
            if not item.judged or item.basis:
                lines.append(f"    Applies when: {item.when}")
            if item.open_checks:
                lines.append(f"    Check first: {'; '.join(item.open_checks)}")
            if item.unmet:
                lines.append(f"    Not met here: {'; '.join(item.unmet)}")
            if item.code:
                lines.append("    Code:")
                lines.extend(f"      {line}" for line in item.code.splitlines())
        blocks.append("\n".join(lines))
        return "\n\n".join(blocks)

    def render_reminders(self) -> str:
        """The reminders of the supplied items, for the end of every request while this
        guidance is in use: the last thing the agent reads before deciding. Appending them
        there, rather than to the guidance block, leaves a cached prompt prefix intact."""
        lines = [f"- {item.reminder}" for item in self.items if item.reminder]
        if not lines:
            return ""
        return "Before you continue, check:\n" + "\n".join(lines)


class Adapter(Protocol):
    name: str

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance: ...


_DOC_ID_PREFIX = re.compile(r"^\d{4}\.[a-z0-9-]+\.[a-z0-9-]+\s*[—–-]\s*", re.IGNORECASE)
_UNREAD_SUFFIX = re.compile(r"\s*\(passages not yet learned from\)\s*$", re.IGNORECASE)


def _document_title(unit: ExperienceUnit) -> str | None:
    """Extract a clean paper or document title from ``unit.source`` when it starts with ``doc:``."""
    raw = (unit.source or "").strip()
    if not raw.startswith("doc:"):
        return None
    title = raw.removeprefix("doc:").strip()
    title = _DOC_ID_PREFIX.sub("", title)
    title = _UNREAD_SUFFIX.sub("", title).strip()
    return title or None


def _item(
    selected: Selected, points: list[str] | None = None, *, intent_first: bool = False
) -> GuidanceItem:
    unit: ExperienceUnit = selected.unit
    point = None
    if points and selected.point is not None and 0 <= selected.point < len(points):
        point = points[selected.point]
    text = selected.text or unit.guidance_text(details=True)
    return GuidanceItem(
        unit_id=unit.id,
        form=unit.form,
        text=selected.adapted or text,
        original=text,
        when=unit.conditions.when,
        function=unit.application or _DEFAULT_FUNCTION[unit.form],
        open_checks=selected.open_checks,
        unmet=selected.unmet,
        source=selected.source,
        reliability=unit.reliability.mean,
        version=unit.version,
        code=unit.guidance.code if isinstance(unit.guidance, Procedure) else None,
        reminder=selected.reminder or unit.reminder,
        adapted=selected.adapted is not None,
        judged=selected.adapted is not None,
        scope=selected.scope,
        condensed=selected.condensed,
        origin_title=_document_title(unit),
        domain=unit.domain,
        goal=unit.intent.text() if intent_first and unit.intent else unit.goal,
        basis="; ".join(
            filter(
                None,
                [
                    evidence_basis(unit),
                    *(c.statement for c in unit.conditions.facets().evidence if intent_first),
                ],
            )
        )
        or None,
        library_id=selected.library_id,
        library_name=selected.library_name,
        point=point,
    )


class DirectUse:
    """Supply the selected guidance as stored, under the request's decision points when the
    query brought them (``SituatedGuidance.points``). The default, with or without an LLM:
    rewriting what does not need it only risks distorting guidance its evidence supports, and
    a plan built around the selected units lets them crowd the request's other decision points
    out (design.md section 1)."""

    name = "direct"

    def __init__(self, *, intent_first: bool = False):
        self.intent_first = intent_first

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        return SituatedGuidance(
            decision=selection.decision,
            items=[
                _item(s, selection.points, intent_first=self.intent_first) for s in selection.items
            ],
            reason=selection.reason,
            adapter=self.name,
            points=selection.points if query.points else [],
        )


class _Rewrite(BaseModel):
    unit_id: str
    text: str


class _Rewrites(BaseModel):
    items: list[_Rewrite]


_REWRITE_RULES = (
    "Rewrite only by removing what does not bear on the current task, replacing abstract "
    "references with entities, files, tools, or values the task already names, and "
    "reordering. Do not add sources, tools, commands, steps, parameters, entities, numbers, "
    "or conclusions that neither the stored guidance nor the task contains. Keep its checks "
    "and limits, and do not copy the applicability conditions into the text."
)


class _LLMAdapter:
    """Rewrites the selected guidance in one call. A rewrite longer than ``max_chars`` keeps
    the stored text for that item rather than being cut, since a cut can lose a check."""

    name = "llm"
    instruction = ""

    def __init__(
        self, llm: LLM, *, max_chars: int = 600, max_total_chars: int | None = None
    ) -> None:
        self.llm = llm
        self.max_chars = max_chars
        self.max_total_chars = max_total_chars

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        base = DirectUse().adapt(selection, query, context)
        return self._rewrite(base, query, context, extra="")

    def _rewrite(
        self, base: SituatedGuidance, query: Query, context: Context, extra: str
    ) -> SituatedGuidance:
        if base.is_empty():
            return base.model_copy(update={"adapter": self.name})
        if not extra and all(i.judged and i.adapted for i in base.items):
            return base
        listing = "\n\n".join(
            f"unit_id: {i.unit_id}\nform: {i.form}\n"
            + (f"goal: {i.goal}\n" if i.goal else "")
            + f"applies when: {i.when}\nguidance:\n{i.text}"
            for i in base.items
        )
        tools = context.tools if context.tools is not None else "unknown"
        permissions = context.permissions if context.permissions is not None else "unknown"
        prompt = (
            f"{self.instruction}\n\n{_REWRITE_RULES} Use at most {self.max_chars} characters "
            "per item. Return every unit_id, unchanged if no change is needed."
            f"\n\nCurrent task: {query.task}\n"
            f"Subgoal: {query.subgoal or '-'}\n"
            f"Decision points: {'; '.join(base.points or query.points) or '-'}\n"
            f"Observed symptoms: {'; '.join(query.symptoms) or '-'}\n"
            f"Latest observation: {'; '.join(query.observations) or '-'}\n"
            f"Available tools: {tools}\n"
            f"Permissions: {permissions}\n"
            f"{extra}\nSelected guidance:\n\n{listing}"
        )
        try:
            out = complete_json(self.llm, prompt, _Rewrites)
        except Exception:  # a provider error must not break the agent's loop, as in the judge
            out = None
        if out is None:
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        rewrites = {
            r.unit_id: r.text.strip()
            for r in out.items
            if r.text.strip() and len(r.text.strip()) <= self.max_chars
        }
        items = [
            item.model_copy(update={"text": rewrites[item.unit_id], "adapted": True})
            if rewrites.get(item.unit_id, item.text.strip()) != item.text.strip()
            else item
            for item in base.items
        ]
        if (
            self.max_total_chars is not None
            and sum(len(i.text) for i in items) > self.max_total_chars
        ):
            # Preserve complete guidance and its dependencies when rewriting expands it.
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        return base.model_copy(update={"items": items, "adapter": self.name})


class ContextualGrounding(_LLMAdapter):
    """Bind references in the guidance to the current entities, files, tools, and interface."""

    name = "contextual_grounding"
    instruction = (
        "Rewrite each guidance item so that its references point to the entities, files, "
        "tools, and interface elements of the current task."
    )


class GuidanceSpecialization(_LLMAdapter):
    """Reduce each item to the check or action that matters for the current decision."""

    name = "guidance_specialization"
    instruction = (
        "Reduce each guidance item to the part that matters for the current decision, stated "
        "as a concrete check or action."
    )


class ProceduralReconfiguration(_LLMAdapter):
    """Remove or reorder procedure steps to fit current tools and state. Inserting steps is
    not done: nothing in the library would support them."""

    name = "procedural_reconfiguration"
    instruction = (
        "For procedures, remove or reorder steps so they fit the current tools, permissions, "
        "and state, keeping every step's preconditions established before it runs. A step "
        "the stored guidance does not contain is not yours to add. Leave items that are not "
        "procedures unchanged."
    )


class FeedbackRevision(_LLMAdapter):
    """Revise guidance already supplied in this episode after feedback exposes a mismatch."""

    name = "feedback_revision"
    instruction = (
        "The guidance below was supplied earlier in this episode and the feedback shows a "
        "mismatch. Revise each item so that it fits what the feedback revealed."
    )

    def revise(
        self, guidance: SituatedGuidance, feedback: str, query: Query, context: Context
    ) -> SituatedGuidance:
        revised = self._rewrite(guidance, query, context, extra=f"Feedback: {feedback}\n")
        return revised.model_copy(update={"usage_id": guidance.usage_id})


ADAPTER_NAMES: tuple[str, ...] = (
    "direct",
    "contextual_grounding",
    "guidance_specialization",
    "procedural_reconfiguration",
)


def adapter_from_name(
    name: str, llm: LLM | None = None, *, max_total_chars: int | None = None
) -> Adapter:
    """Build a built-in adapter by name. LLM-backed adapters require ``llm``."""
    key = (name or "direct").strip().lower()
    if key == "direct":
        return DirectUse()
    if key not in ADAPTER_NAMES:
        raise ValueError(
            f"unknown adapter {name!r}; expected one of {', '.join(ADAPTER_NAMES)}"
        )
    if llm is None:
        raise ValueError(f"adapter {key!r} needs an LLM")
    if key == "contextual_grounding":
        return ContextualGrounding(llm, max_total_chars=max_total_chars)
    if key == "guidance_specialization":
        return GuidanceSpecialization(llm, max_total_chars=max_total_chars)
    return ProceduralReconfiguration(llm, max_total_chars=max_total_chars)
