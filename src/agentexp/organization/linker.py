"""Relations that organization can establish on its own. Each records how it was checked:
a source link is observed, an embedding neighbor is only similar."""

from __future__ import annotations

import numpy as np

from agentexp.model import ExperienceUnit, Relation
from agentexp.store.base import GraphStore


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
    """``similar_to`` links to admitted units of the same form whose guidance nearly matches."""
    vector = _guidance_vector(store, unit.id)
    if vector is None:
        return []
    existing = {r.dst for r in store.relations(unit.id, types=["similar_to"])}
    added = []
    for other_id, _ in store.search_vectors(vector.tolist(), limit=limit * 3):
        if other_id == unit.id or other_id in existing:
            continue
        other = store.get_unit(other_id)
        if other is None or other.status != "admitted" or other.form != unit.form:
            continue
        other_vector = _guidance_vector(store, other_id)
        if other_vector is None:
            continue
        similarity = float(np.dot(vector, other_vector))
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


def _guidance_vector(store: GraphStore, unit_id: str) -> np.ndarray | None:
    for key in store.keys(unit_id):
        if key.kind == "guidance" and key.vector:
            v = np.asarray(key.vector, dtype=np.float64)
            norm = np.linalg.norm(v)
            return v / norm if norm else None
    return None
