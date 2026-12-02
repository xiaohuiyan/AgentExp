"""Index keys: the access points through which later requests find a unit.

A unit filed only under the task it was learned in is missed by a new task that has the same
problem under a different description, so each unit is keyed several ways: by its guidance,
by its applicability conditions, by the tasks behind its evidence, and by the symptoms
(error signatures) observable before the remedy is known.
"""

from __future__ import annotations

from agentexp.llm.base import Embedder, embed
from agentexp.model import ExperienceUnit, Precedent, StepSpan
from agentexp.store.base import GraphStore, IndexKey, KeyKind


def index_keys(store: GraphStore, embedder: Embedder, unit: ExperienceUnit) -> list[IndexKey]:
    texts: list[tuple[KeyKind, str]] = [("guidance", unit.guidance_text())]
    condition = "; ".join([unit.conditions.when] + [c.statement for c in unit.conditions.items])
    texts.append(("condition", condition))

    cited: list[tuple[str, StepSpan | None]] = [
        (e.trajectory_id, e.step_span) for e in unit.evidence if e.role == "supports"
    ]
    if isinstance(unit.guidance, Precedent):
        cited.insert(0, (unit.guidance.trajectory_id, unit.guidance.step_span))
    tasks: list[str] = []
    symptoms: list[str] = []
    for trajectory_id, span in cited:
        trajectory = store.get_trajectory(trajectory_id)
        if trajectory is None:
            continue
        if trajectory.task not in tasks:
            tasks.append(trajectory.task)
        start, end = span if span else (0, len(trajectory.steps) - 1)
        for index, error in trajectory.errors():
            if start <= index <= end and error not in symptoms:
                symptoms.append(error)
    texts += [("task", t) for t in tasks] + [("symptom", s) for s in symptoms]
    tags = [t for t in unit.tags if ":" not in t]
    if tags:
        texts.append(("tag", " ".join(tags)))

    vectors = embed(embedder, [text for _, text in texts])
    return [
        IndexKey(kind=kind, text=text, vector=vector)
        for (kind, text), vector in zip(texts, vectors, strict=True)
    ]


def index_unit(store: GraphStore, embedder: Embedder, unit: ExperienceUnit) -> None:
    store.put_keys(unit.id, index_keys(store, embedder, unit))
