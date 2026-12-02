"""Import Agent Skills (folders with a ``SKILL.md``) as authored procedural experience.

Skills that people write from their own practice are experience grounded in human
trajectories. They enter through admission, not formation, and usually carry no recorded
execution evidence; their stated description becomes the applicability condition.
"""

from __future__ import annotations

import re
from pathlib import Path

from agentexp.model import Conditions, ExperienceUnit, Procedure, Reliability

_STEP = re.compile(r"^(?:\d+[.)]|[-*])\s+(.*\S)\s*$")


def load_skill(path: str | Path) -> ExperienceUnit:
    """Load one skill from its folder or from its ``SKILL.md`` file."""
    path = Path(path)
    skill_md = path / "SKILL.md" if path.is_dir() else path
    folder = skill_md.parent
    meta, body = _split_front_matter(skill_md.read_text(encoding="utf-8"))
    name = str(meta.get("name") or folder.name)
    description = str(meta.get("description") or "").strip()
    steps = [m.group(1) for line in body.splitlines() if (m := _STEP.match(line))]
    return ExperienceUnit(
        guidance=Procedure(name=name, description=description, steps=steps, body=body.strip()),
        conditions=Conditions(when=description or f"Tasks that call for the {name} skill"),
        origin="human_authored",
        formed_by="import:agent-skill",
        tags=["skill", f"source:{folder.as_posix()}"],
        reliability=Reliability(notes="Authored skill; no recorded source trajectories."),
    )


def import_skills(root: str | Path) -> list[ExperienceUnit]:
    """Load every ``SKILL.md`` under ``root``."""
    return [
        load_skill(p).model_copy(update={"source": f"skills:{p.parent.as_posix()}"})
        for p in sorted(Path(root).rglob("SKILL.md"))
    ]


def _split_front_matter(text: str) -> tuple[dict[str, object], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    try:
        end = next(i for i in range(1, len(lines)) if lines[i].strip() == "---")
    except StopIteration:
        return {}, text
    header, body = "\n".join(lines[1:end]), "\n".join(lines[end + 1 :])
    try:
        import yaml  # type: ignore[import-untyped]

        meta = yaml.safe_load(header) or {}
        return (meta if isinstance(meta, dict) else {}), body
    except ImportError:
        return _parse_simple_yaml(header), body


def _parse_simple_yaml(header: str) -> dict[str, object]:
    """Fallback for flat ``key: value`` front matter when PyYAML is not installed."""
    meta: dict[str, object] = {}
    for line in header.splitlines():
        if ":" in line and not line.startswith((" ", "\t", "#")):
            key, _, value = line.partition(":")
            meta[key.strip()] = value.strip().strip("'\"")
    return meta
