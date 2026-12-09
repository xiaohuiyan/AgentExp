"""Experience learned by reading: lessons and procedures from an article or paper.

The document arrives as a reading trajectory (see ``agentexp.io.documents``), one step per
passage. The former keeps only guidance an agent can act on, one item per problem with the
analysis and decision reasoning the document gives for it, cites the passages behind it, and
quotes one of them verbatim; a unit whose quote is not in the passages it cites is
dropped, since the model would then be stating something the document does not say.

A result holds in the setting it was obtained in. Each item from a document (not from a skill)
states that setting, its scope: the models, languages, tasks or data the cited evidence comes
from. It becomes a non-essential condition, so an agent sees how far the evidence reaches
before following it; an item without one is dropped. Limitations and failure cases the document
reports become exclusion conditions; none are asked for where the document gives none.

Nothing learned this way has been seen to work: the units carry no outcome label, and
admission records that they are not yet observed in execution.

Every unit carries the document's publication time as ``source_time``. When the reading
trajectory does not record one, the model is asked for the date the passages themselves state
(a paper's title page, an article's dateline); a date whose year is not in the passages read is
not taken. With neither, ``source_time`` stays unset.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from pydantic import BaseModel

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DEFAULT_LANGUAGE,
    REASONING_HELP,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    Spans,
    language_help,
)
from agentexp.io.documents import section_path
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceType,
    ExperienceUnit,
    Granularity,
    Lesson,
    Procedure,
    Reliability,
    Trajectory,
    parse_source_time,
)

NOT_OBSERVED = "Learned from a document; not yet observed in execution."


class _Item(ReasonedOut):
    when: str
    conditions: list[ConditionOut] = []
    scope: str = ""
    evidence_spans: Spans
    quote: str
    types: list[ExperienceType] = []
    granularity: Granularity = "task"


class _LessonOut(_Item):
    text: str


class _ProcedureOut(_Item):
    name: str
    description: str = ""
    steps: list[str]
    preconditions: list[str] = []
    termination: str | None = None


class _ReadOut(BaseModel):
    lessons: list[_LessonOut] = []
    procedures: list[_ProcedureOut] = []
    published: str = ""


_PROMPT = """You are reading a document to learn experience for LLM agents.
Document: {title}
{focus}
Passages {first}-{last} of {total}, each numbered [i]:

{passages}

Extract guidance that an agent could act on in a later task. Organize it around the problems
or decisions an agent will face, not around sentences of the text: one item per problem,
gathering every rule, step, and caveat the document gives for it, so the item is complete on
its own. Cover every distinct problem these passages give actionable guidance for; merge only
items about the same problem. Do not split one problem across items, and do not give the same
problem both as a lesson and as a procedure.
- lessons: for a decision or check; "text" says in one or two sentences what to do, avoid, or
  check, readable without the document;
- procedures: for a task the document describes how to carry out in order.
Do not summarize findings, restate facts, or describe the document itself. Keep an item only if
it changes what an agent would do. Where the authors report a result, turn it into a
conditional recommendation scoped no wider than the document supports (their setting, models,
tasks); the reported result belongs in the analysis as the reason for it.

{reasoning_help}

For each item also give:
- "when": the situations in which it applies, specific enough that an agent can tell before
  acting whether its task is one of them;
- "scope": the setting the guidance rests on, as the document states it: the models (and their
  size), languages, tasks or datasets, and data conditions of the reported evidence, or for
  advice given without experiments, the setting the authors speak from. Name only what the
  document states; do not widen it;
- "conditions": where the document reports a limitation, a failure case, or a setting in which
  the result did not hold, state it as a condition with "excludes": true. Do not add an
  exclusion the document does not give;
- "evidence_spans": a list of the passage ranges it rests on, each [start, end] (inclusive, using
  the numbers above), for example [[2, 2], [4, 5]];
- "quote": a short sentence or phrase copied exactly from one of those passages.
{key_help}{published_help}
Return at most {n} items in total. If these passages contain nothing an agent could act on,
return empty lists."""


_PUBLISHED_HELP = """
Also give "published": the date this document itself was published, as YYYY, YYYY-MM or
YYYY-MM-DD, only if these passages state it (a date on the title page, a dateline, a "published"
or "submitted" line). Leave it empty otherwise; do not infer it from cited works or events."""


class DocumentFormer:
    """Reads a reading trajectory in windows of consecutive passages. Needs an LLM."""

    name = "document"

    def __init__(
        self,
        llm: LLM,
        *,
        focus: str = "",
        max_units: int = 12,
        window_chars: int = 12_000,
        progress: Callable[[int, int], None] | None = None,
        language: str = DEFAULT_LANGUAGE,
    ) -> None:
        self.llm = llm
        self.language = language
        self.focus = focus.strip()
        self.max_units = max_units
        self.window_chars = window_chars
        self.progress = progress
        """Called with (windows read, windows in all) as the document is read."""

    def windows(self, trajectory: Trajectory) -> list[tuple[int, int]]:
        """Consecutive passage ranges [start, end] of about ``window_chars`` each."""
        spans: list[tuple[int, int]] = []
        start, size = 0, 0
        for i, step in enumerate(trajectory.steps):
            length = len(step.action) + len(step.observation) + 8
            if i > start and size + length > self.window_chars:
                spans.append((start, i - 1))
                start, size = i, 0
            size += length
        if trajectory.steps:
            spans.append((start, len(trajectory.steps) - 1))
        return spans

    @staticmethod
    def quota(room: int, windows_left: int) -> int:
        """Items asked of the next window: what is left of ``max_units``, shared evenly by the
        windows still to read. Every part of the document gets its share, so the end of a long
        document is not left unread; what an earlier window does not use passes to later ones,
        and a short document read in one window may yield all of ``max_units``."""
        return -(-room // max(1, windows_left))

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        result = FormationResult()
        seen: set[str] = set()
        info = trajectory.environment.get("document") or {}
        title = str(info.get("title") or trajectory.task)
        kind = "skill" if info.get("kind") == "skill" else "doc"
        published = parse_source_time(info.get("published"))
        windows = self.windows(trajectory)
        for index, (start, end) in enumerate(windows):
            if self.progress is not None:
                self.progress(index, len(windows))
            room = self.max_units - len(result.units)
            if room <= 0:
                break
            quota = self.quota(room, len(windows) - index)
            prompt = _PROMPT.format(
                title=title,
                focus=f"The experience is for: {self.focus}" if self.focus else "",
                first=start,
                last=end,
                total=len(trajectory.steps),
                passages=_render(trajectory, start, end),
                key_help=CONDITION_KEY_HELP,
                published_help="" if published or kind == "skill" else _PUBLISHED_HELP,
                reasoning_help=REASONING_HELP,
                n=quota,
            )
            prompt += f"\n\n{language_help(self.language)}"
            out = complete_json(self.llm, prompt, _ReadOut)
            if out is None:
                result.errors.append(f"{self.name}: no valid output for passages {start}-{end}")
                continue
            if not published and kind != "skill":
                published = _stated_date(out.published, trajectory, start, end)
            items: list[_LessonOut | _ProcedureOut] = [*out.lessons, *out.procedures]
            for item in items[:quota]:
                unit = self._unit(item, trajectory, title, kind, self.language)
                # The directive identifies an item; its analysis may be worded differently.
                key = _norm(item.text if isinstance(item, _LessonOut) else item.name)
                if key in seen:
                    continue
                seen.add(key)
                problem = _grounding_problem(item, trajectory) or (
                    "states no evidence scope" if kind == "doc" and not item.scope.strip() else None
                )
                if problem:
                    result.rejected.append((unit, problem))
                else:
                    result.units.append(unit)
        if self.progress is not None:
            self.progress(len(windows), len(windows))
        if published:  # found in a later window: the earlier units come from the same document
            for unit in [*result.units, *(u for u, _ in result.rejected)]:
                unit.source_time = published
        return result

    def _unit(
        self,
        item: _LessonOut | _ProcedureOut,
        trajectory: Trajectory,
        title: str,
        kind: str,
        language: str,
    ) -> ExperienceUnit:
        if isinstance(item, _LessonOut):
            guidance: Lesson | Procedure = Lesson(
                text=item.text, analysis=item.analysis, reasoning=item.reasoning
            )
            application = "decision"
        else:
            guidance = Procedure(
                name=item.name,
                description=item.description,
                steps=item.steps,
                preconditions=item.preconditions,
                termination=item.termination,
                analysis=item.analysis,
                reasoning=item.reasoning,
            )
            application = "procedure_reuse"
        return ExperienceUnit(
            title=item.title,
            guidance=guidance,
            conditions=Conditions(
                when=item.when,
                items=[c.to_condition() for c in item.conditions]
                + ([scope_condition(item.scope, language)] if item.scope.strip() else []),
            ),
            evidence=[
                EvidenceRef(
                    trajectory_id=trajectory.id,
                    step_span=span,
                    derived=True,
                    note=f"quote: {item.quote.strip()}"[:300],
                )
                for span in item.evidence_spans
            ],
            reliability=Reliability(notes=NOT_OBSERVED),
            types=item.types,
            granularity=item.granularity,
            application=application,
            origin="imported",
            source=f"{kind}:{title}",
            formed_by=self.name,
            task_family=trajectory.task_family,
            tags=["document", "skill"] if kind == "skill" else ["document"],
        )


_SCOPE_STATEMENT = {
    "zh": "任务场景接近证据来源：{scope}",
    "en": "the setting resembles the one the evidence comes from: {scope}",
}


def scope_condition(scope: str, language: str = DEFAULT_LANGUAGE) -> Condition:
    """The setting a document's evidence comes from, as a condition: not essential, since
    guidance may well hold beyond it, and without a key, so it is left to the agent to judge."""
    template = _SCOPE_STATEMENT.get(language, _SCOPE_STATEMENT["en"])
    return Condition(
        kind="task", statement=template.format(scope=scope.strip()), essential=False
    )


def _stated_date(raw: str, trajectory: Trajectory, start: int, end: int) -> str | None:
    """A publication date the model read in passages ``start``..``end``, taken only if its
    year is written in them."""
    date = parse_source_time(raw.strip()) if raw.strip() else None
    if date is None:
        return None
    text = " ".join(trajectory.steps[i].observation for i in range(start, end + 1))
    return date if date[:4] in text else None


def _render(trajectory: Trajectory, start: int, end: int) -> str:
    lines = []
    for i in range(start, end + 1):
        step = trajectory.steps[i]
        section = section_path(step)
        header = f"[{i}]" + (f" ({section})" if section else "")
        lines.append(f"{header}\n{step.observation}")
    return "\n\n".join(lines)


def _grounding_problem(item: _LessonOut | _ProcedureOut, trajectory: Trajectory) -> str | None:
    """Spans that do not exist are left to the formation check; here the quote must be in the
    passages cited."""
    if not item.evidence_spans:
        return "cites no passages"
    if not all(trajectory.span_exists(s) for s in item.evidence_spans):
        return None
    quote = _norm(item.quote)
    if len(quote) < 8:
        return "no quote from the cited passages"
    cited = " ".join(
        _norm(trajectory.steps[i].observation)
        for start, end in item.evidence_spans
        for i in range(start, end + 1)
    )
    if quote not in cited:
        return "the quote is not in the cited passages"
    return None


_QUOTES = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'", "–": "-", "—": "-"})


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES)).strip().casefold()
