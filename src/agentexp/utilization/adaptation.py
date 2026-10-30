"""Experience adaptation and application: turn the selected set into situated guidance A_{k,t}
for the current decision. Adaptation never writes a unit; an in-episode correction becomes
experience only through formation and maintenance."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel

from agentexp.llm.base import LLM, complete_json
from agentexp.model import ApplicationFunction, ExperienceUnit, Form, Procedure
from agentexp.utilization.context import Context, Query
from agentexp.utilization.selection import Selection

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
    code: str | None = None
    adapted: bool = False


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
        """A prompt block for the executor; empty when there is nothing to supply."""
        if not self.items:
            return ""
        lines = [
            "Experience from earlier tasks. Check it against the current situation before "
            "relying on it; current observations take precedence."
        ]
        for n, item in enumerate(self.items, 1):
            label = {"trajectory": "precedent", "semantic": "lesson", "procedural": "procedure"}
            lines.append(f"[{n}] {label[item.form]} (reliability {item.reliability:.2f})")
            lines.extend(f"    {line}" for line in item.text.splitlines())
            lines.append(f"    Applies when: {item.when}")
            if item.open_checks:
                lines.append(f"    Check first: {'; '.join(item.open_checks)}")
            if item.unmet:
                lines.append(f"    Not met here: {'; '.join(item.unmet)}")
            if item.code:
                lines.append("    Code:")
                lines.extend(f"      {line}" for line in item.code.splitlines())
        return "\n".join(lines)


class Adapter(Protocol):
    name: str

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance: ...


def _item(
    unit: ExperienceUnit, source: str, open_checks: list[str], unmet: list[str]
) -> GuidanceItem:
    text = unit.guidance_text()
    return GuidanceItem(
        unit_id=unit.id,
        form=unit.form,
        text=text,
        original=text,
        when=unit.conditions.when,
        function=unit.application or _DEFAULT_FUNCTION[unit.form],
        open_checks=open_checks,
        unmet=unmet,
        source=source,
        reliability=unit.reliability.mean,
        code=unit.guidance.code if isinstance(unit.guidance, Procedure) else None,
    )


class DirectUse:
    """Supply the selected guidance as stored. The default: rewriting what does not need it
    only risks distorting guidance its evidence supports."""

    name = "direct"

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        return SituatedGuidance(
            decision=selection.decision,
            items=[_item(s.unit, s.source, s.open_checks, s.unmet) for s in selection.items],
            reason=selection.reason,
            adapter=self.name,
        )


class _Rewrite(BaseModel):
    unit_id: str
    text: str


class _Rewrites(BaseModel):
    items: list[_Rewrite]


class _LLMAdapter:
    name = "llm"
    instruction = ""

    def __init__(self, llm: LLM) -> None:
        self.llm = llm

    def adapt(self, selection: Selection, query: Query, context: Context) -> SituatedGuidance:
        base = DirectUse().adapt(selection, query, context)
        return self._rewrite(base, query, context, extra="")

    def _rewrite(
        self, base: SituatedGuidance, query: Query, context: Context, extra: str
    ) -> SituatedGuidance:
        if base.is_empty():
            return base.model_copy(update={"adapter": self.name})
        listing = "\n\n".join(
            f"unit_id: {i.unit_id}\nform: {i.form}\napplies when: {i.when}\nguidance:\n{i.text}"
            for i in base.items
        )
        tools = context.tools if context.tools is not None else "unknown"
        permissions = context.permissions if context.permissions is not None else "unknown"
        prompt = (
            f"{self.instruction}\n\nPreserve what the stored guidance supports; do not add "
            "guidance it does not contain. Return every unit_id, unchanged if no change is "
            f"needed.\n\nCurrent task: {query.task}\n"
            f"Subgoal: {query.subgoal or '-'}\n"
            f"Observed symptoms: {'; '.join(query.symptoms) or '-'}\n"
            f"Available tools: {tools}\n"
            f"Permissions: {permissions}\n"
            f"{extra}\nSelected guidance:\n\n{listing}"
        )
        out = complete_json(self.llm, prompt, _Rewrites)
        if out is None:
            return base.model_copy(update={"adapter": f"{self.name} (fallback: direct)"})
        rewrites = {r.unit_id: r.text for r in out.items}
        items = [
            item.model_copy(update={"text": rewrites[item.unit_id], "adapted": True})
            if rewrites.get(item.unit_id, item.text).strip() != item.text.strip()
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
    """Insert, remove, or reorder procedure steps to fit current tools and state."""

    name = "procedural_reconfiguration"
    instruction = (
        "For procedures, insert, remove, or reorder steps so they fit the current tools, "
        "permissions, and state. Leave items that are not procedures unchanged."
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
