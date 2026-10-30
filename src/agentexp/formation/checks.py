"""Formation checks: a candidate must cite trajectory segments that exist and must state when
it applies. Correctness and benefit are left to maintenance."""

from __future__ import annotations

from collections.abc import Mapping

from agentexp.model import ExperienceUnit, Precedent, Trajectory


def check_candidate(unit: ExperienceUnit, trajectories: Mapping[str, Trajectory]) -> list[str]:
    """Problems that disqualify a candidate; empty when it passes."""
    problems: list[str] = []
    if unit.status != "candidate":
        problems.append(f"formation must produce candidates, got status {unit.status!r}")
    if not unit.conditions.when.strip():
        problems.append("missing applicability conditions")
    # Authored skills are grounded in their authors' practice, which is rarely recorded.
    if not unit.evidence and unit.origin == "agent_formed":
        problems.append("no execution evidence: cite the trajectory segments behind it")
    refs = [(e.trajectory_id, e.step_span) for e in unit.evidence]
    if isinstance(unit.guidance, Precedent):
        refs.append((unit.guidance.trajectory_id, unit.guidance.step_span))
    for trajectory_id, span in refs:
        trajectory = trajectories.get(trajectory_id)
        if trajectory is None:
            problems.append(f"cites unknown trajectory {trajectory_id}")
        elif span is not None and not trajectory.span_exists(span):
            problems.append(f"step span {list(span)} not in trajectory {trajectory_id}")
    return problems
