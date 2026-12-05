"""Relations that organization can establish on its own. Each records how it was checked:
a source link is observed, an embedding neighbor is only similar."""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from agentexp.llm.base import LLM, complete_json
from agentexp.model import ExperienceUnit, Relation
from agentexp.store.base import GraphStore
from agentexp.text import lexical_similarity


def link_provenance(store: GraphStore, unit: ExperienceUnit) -> list[Relation]:
    """``derived_from`` links from a unit to the stored trajectories its evidence cites."""
    existing = {r.dst for r in store.relations(unit.id, types=["derived_from"])}
    added = []
    for ref in unit.evidence:
        if ref.role != "supports" or ref.trajectory_id in existing:
            continue
        if store.get_trajectory(ref.trajectory_id) is None:
            continue
        rel = Relation(
            type="derived_from",
            src=unit.id,
            dst=ref.trajectory_id,
            check="observed",
            evidence=[ref],
        )
        store.add_relation(rel)
        existing.add(ref.trajectory_id)
        added.append(rel)
    return added


def link_similar(
    store: GraphStore, unit: ExperienceUnit, threshold: float = 0.9, limit: int = 10
) -> list[Relation]:
    """``similar_to`` links to admitted units of the same form whose guidance nearly matches,
    using guidance vectors when available and content-word sequence similarity otherwise."""
    vector = _guidance_vector(store, unit.id)
    text = unit.guidance_text(reasoning=False)
    # Similarity is symmetric: an edge either way already links the pair.
    existing = {
        r.dst if r.src == unit.id else r.src
        for r in store.relations(unit.id, types=["similar_to"], direction="both")
    }
    candidates = (
        store.search_vectors(vector.tolist(), limit=limit * 3)
        if vector is not None
        else store.search_lexical(text, limit=limit * 3)
    )
    added = []
    for other_id, _ in candidates:
        if other_id == unit.id or other_id in existing:
            continue
        other = store.get_unit(other_id)
        if other is None or other.status != "admitted" or other.form != unit.form:
            continue
        if vector is not None:
            other_vector = _guidance_vector(store, other_id)
            if other_vector is None:
                continue
            similarity = float(np.dot(vector, other_vector))
        else:
            similarity = lexical_similarity(text, other.guidance_text(reasoning=False))
        if similarity >= threshold:
            rel = Relation(
                type="similar_to",
                src=unit.id,
                dst=other_id,
                weight=similarity,
                check="similarity",
            )
            store.add_relation(rel)
            added.append(rel)
            if len(added) >= limit:
                break
    return added


class _Judged(BaseModel):
    ref: str
    type: Literal["requires", "conflicts_with", "alternative_to"]
    why: str = ""


class _JudgedRelations(BaseModel):
    relations: list[_Judged]


_RELATE_PROMPT = """Decide how a new piece of stored experience relates to others in the same \
library. Report only relations that follow from the text; most pairs have none.

- requires: the new item cannot be followed correctly unless the other is followed too.
- conflicts_with: following both in the same situation is contradictory.
- alternative_to: either one handles the same situation, so one of them is enough.

## New item
{new}

## Others
{others}

Return {{"relations": [{{"ref": "N1", "type": "requires", "why": "..."}}]}}."""


def _described(unit: ExperienceUnit) -> str:
    text = unit.guidance_text(reasoning=False, details=True)
    return f"Applies when: {unit.conditions.when}\n{text}"


def link_judged(
    store: GraphStore, llm: LLM, unit: ExperienceUnit, limit: int = 5
) -> list[Relation]:
    """``requires``, ``conflicts_with``, and ``alternative_to`` links between an admitted unit
    and the admitted units nearest to it by wording, as a model judges them in one call.
    Selection acts on these relations, and nothing else proposes them. A failed or
    malformed answer links nothing."""
    related = {
        r.dst if r.src == unit.id else r.src
        for r in store.relations(unit.id, direction="both")
    }
    query = f"{unit.conditions.when}\n{unit.guidance_text(reasoning=False)}"
    others: dict[str, ExperienceUnit] = {}
    for other_id, _ in store.search_lexical(query, limit=limit * 4):
        other = store.get_unit(other_id)
        if other is None or other.id == unit.id or other.id in related:
            continue
        if other.status == "admitted":
            others[f"N{len(others) + 1}"] = other
        if len(others) >= limit:
            break
    if not others:
        return []
    prompt = _RELATE_PROMPT.format(
        new=_described(unit),
        others="\n\n".join(f"[{ref}] {_described(o)}" for ref, o in others.items()),
    )
    try:
        out = complete_json(llm, prompt, _JudgedRelations)
    except Exception:  # a provider error must not undo the maintenance already applied
        return []
    added = []
    for judged in out.relations if out else []:
        other = others.pop(judged.ref.strip().upper(), None)
        if other is None:
            continue
        rel = Relation(
            type=judged.type, src=unit.id, dst=other.id, check="llm_judged", note=judged.why
        )
        store.add_relation(rel)
        added.append(rel)
    return added


def _guidance_vector(store: GraphStore, unit_id: str) -> np.ndarray | None:
    for key in store.keys(unit_id):
        if key.kind == "guidance" and key.vector:
            v = np.asarray(key.vector, dtype=np.float64)
            norm = np.linalg.norm(v)
            return v / norm if norm else None
    return None
