"""Experience adaptation and application: turn the selected set into situated guidance A_{k,t}
for the current decision. Adaptation never writes a unit; an in-episode correction becomes
experience only through formation and maintenance."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from agentexp.llm.base import LLM, complete_json
from agentexp.model import ApplicationFunction, ExperienceUnit, Form, Procedure
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import Selected, Selection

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
    """Supplied without its decision reasoning (see ``Selected.condensed``)."""


class SituatedGuidance(BaseModel):
    """A_{k,t}: guidance supplied for one decision, possibly empty. Ephemeral by design."""

    decision: Literal["use", "none", "renew_search", "not_triggered"]
    items: list[GuidanceItem] = []
    reason: str = ""
    adapter: str = "direct"
    usage_id: str | None = None

    def is_empty(self) -> bool:
        return not self.items

    def unit_ids(self) -> list[str]:
        return [i.unit_id for i in self.items]

    def render(self) -> str:
        """A prompt block for the executor; empty when there is nothing to supply. Unit ids
        stay out of the text so they cannot leak into the agent's output."""
        if not self.items:
            return ""
        lines = [
            "Experience from earlier tasks. Check it against the current situation before "
            "relying on it; current observations take precedence, and so do your instructions "
            "and the task's requirements where they conflict with it."
        ]
        for n, item in enumerate(self.items, 1):
            label = {"trajectory": "precedent", "semantic": "lesson", "procedural": "procedure"}
            lines.append(f"[{n}] {label[item.form]} (reliability {item.reliability:.2f})")
            lines.extend(f"    {line}" for line in item.text.splitlines())
            if not item.judged:
                lines.append(f"    Applies when: {item.when}")
            if item.open_checks:
                lines.append(f"    Check first: {'; '.join(item.open_checks)}")
            if item.unmet:
                lines.append(f"    Not met here: {'; '.join(item.unmet)}")
            if item.code:
                lines.append("    Code:")
                lines.extend(f"      {line}" for line in item.code.splitlines())
        return "\n".join(lines)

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


def _item(selected: Selected) -> GuidanceItem:
    unit: ExperienceUnit = selected.unit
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
    )


class DirectUse:
    """Supply the selected guidance as stored. The default: rewriting what does not need it
    only risks distorting guidance its evidence supports."""

    name = "direct"

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        return SituatedGuidance(
            decision=selection.decision,
            items=[_item(s) for s in selection.items],
            reason=selection.reason,
            adapter=self.name,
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

    def __init__(self, llm: LLM, *, max_chars: int = 600) -> None:
        self.llm = llm
        self.max_chars = max_chars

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
            f"unit_id: {i.unit_id}\nform: {i.form}\napplies when: {i.when}\nguidance:\n{i.text}"
            for i in base.items
        )
        tools = context.tools if context.tools is not None else "unknown"
        permissions = context.permissions if context.permissions is not None else "unknown"
        prompt = (
            f"{self.instruction}\n\n{_REWRITE_RULES} Use at most {self.max_chars} characters "
            "per item. Return every unit_id, unchanged if no change is needed."
            f"\n\nCurrent task: {query.task}\n"
            f"Subgoal: {query.subgoal or '-'}\n"
            f"Decision points: {'; '.join(query.points) or '-'}\n"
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
