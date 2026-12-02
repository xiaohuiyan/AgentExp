"""JSONL experience packs: share units, the trajectories they cite, and their relations.

Imported units re-enter as candidates, so the receiving library's admission decides what to
keep. Authorship is preserved: an authored skill stays ``human_authored``.
"""

from __future__ import annotations

import json
from pathlib import Path

from agentexp.model import ExperienceUnit, Precedent, Relation, Status, Trajectory
from agentexp.store.base import GraphStore


def export_pack(
    store: GraphStore, path: str | Path, *, status: Status | list[Status] | None = None
) -> dict[str, int]:
    units = store.list_units(status=status)
    traj_ids: list[str] = []
    for u in units:
        cited = [e.trajectory_id for e in u.evidence]
        if isinstance(u.guidance, Precedent):
            cited.append(u.guidance.trajectory_id)
        traj_ids.extend(t for t in cited if t not in traj_ids)
    trajectories = [t for t in (store.get_trajectory(i) for i in traj_ids) if t is not None]
    nodes = {u.id for u in units} | {t.id for t in trajectories}
    relations: dict[str, Relation] = {}
    for node in nodes:
        for rel in store.relations(node, direction="both"):
            if rel.src in nodes and rel.dst in nodes:
                relations[rel.id] = rel

    lines = [_line("trajectory", t) for t in trajectories]
    lines += [_line("unit", u) for u in units]
    lines += [_line("relation", r) for r in relations.values()]
    Path(path).write_text("".join(lines), encoding="utf-8")
    return {"unit": len(units), "trajectory": len(trajectories), "relation": len(relations)}


def import_pack(store: GraphStore, path: str | Path) -> dict[str, int]:
    counts = {"unit": 0, "trajectory": 0, "relation": 0}
    relations: list[Relation] = []
    with store.transaction():
        for raw in Path(path).read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            record = json.loads(raw)
            kind, data = record["kind"], record["data"]
            if kind == "trajectory":
                traj = Trajectory.model_validate(data)
                if store.get_trajectory(traj.id) is None:
                    store.put_trajectory(traj)
                    counts["trajectory"] += 1
            elif kind == "unit":
                unit = ExperienceUnit.model_validate(data)
                if store.get_unit(unit.id) is None:
                    origin = "human_authored" if unit.origin == "human_authored" else "imported"
                    store.put_unit(
                        unit.model_copy(
                            update={
                                "status": "candidate",
                                "origin": origin,
                                "version": 1,
                                "source": f"pack:{Path(path).name}",
                            }
                        ),
                        operation="import",
                        reason=f"imported from {Path(path).name}",
                    )
                    counts["unit"] += 1
            elif kind == "relation":
                relations.append(Relation.model_validate(data))
        for rel in relations:
            existing = {r.id for r in store.relations(rel.src, direction="out")}
            if rel.id not in existing:
                store.add_relation(rel)
                counts["relation"] += 1
    return counts


def _line(kind: str, record: ExperienceUnit | Trajectory | Relation) -> str:
    return json.dumps({"kind": kind, "data": record.model_dump(mode="json")}) + "\n"
