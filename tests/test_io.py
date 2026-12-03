from pathlib import Path

from agentexp.evaluation import current_reviews
from agentexp.io.packs import export_pack, import_pack
from agentexp.io.skills import import_skills, load_skill
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Procedure,
    Relation,
    Review,
)
from agentexp.store import SQLiteGraphStore

SKILL_MD = """---
name: restore-python-dependency
description: Use when Python tests fail at import time with ModuleNotFoundError in a project that declares its dependencies.
---

# Restore a missing Python dependency

1. Read the import error and note the missing module.
2. Compare declared dependencies with the active environment.
3. Install only a declared dependency that is confirmed missing.
4. Rerun the import check.

Never install undeclared packages.
"""


def write_skill(root: Path, name: str = "restore-python-dependency", text: str = SKILL_MD) -> Path:
    d = root / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return d


def test_load_skill_reads_front_matter_and_steps(tmp_path):
    unit = load_skill(write_skill(tmp_path))
    assert isinstance(unit.guidance, Procedure)
    assert unit.guidance.name == "restore-python-dependency"
    assert unit.guidance.steps[0] == "Read the import error and note the missing module."
    assert len(unit.guidance.steps) == 4
    assert "Never install undeclared packages." in unit.guidance.body
    assert unit.conditions.when.startswith("Use when Python tests fail")


def test_authored_skills_enter_as_candidates_without_evidence(tmp_path):
    unit = load_skill(write_skill(tmp_path))
    assert unit.origin == "human_authored"
    assert unit.status == "candidate"
    assert unit.evidence == []
    assert unit.form == "procedural"


def test_import_skills_walks_a_directory(tmp_path):
    write_skill(tmp_path, "a")
    write_skill(tmp_path / "nested", "b")
    (tmp_path / "notes.md").write_text("not a skill", encoding="utf-8")
    assert len(import_skills(tmp_path)) == 2


def test_skill_without_front_matter_uses_folder_name(tmp_path):
    unit = load_skill(write_skill(tmp_path, "check-env", "Inspect the environment first."))
    assert unit.guidance.name == "check-env"
    assert unit.conditions.when


def test_pack_round_trip_imports_units_as_candidates(tmp_path, repair_trajectory):
    src = SQLiteGraphStore(":memory:")
    lesson = ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies first."),
        conditions=Conditions(when="import failure"),
        evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2))],
        status="admitted",
    )
    proc = ExperienceUnit(
        guidance=Procedure(name="install", steps=["pip install -r requirements.txt"]),
        conditions=Conditions(when="dependency confirmed missing"),
        status="admitted",
    )
    src.put_trajectory(repair_trajectory)
    src.put_unit(lesson)
    src.put_unit(proc)
    src.add_relation(Relation(type="implemented_by", src=lesson.id, dst=proc.id))
    review = Review(
        unit_id=lesson.id,
        unit_version=1,
        content_hash=lesson.content_hash(),
        score=4.0,
        feedback="Say when not to.",
        mechanism_id="mech_exporter",
    )
    src.put_review(review)
    path = tmp_path / "pack.jsonl"
    counts = export_pack(src, path)
    assert counts == {"unit": 2, "trajectory": 1, "relation": 1, "review": 1}

    dst = SQLiteGraphStore(":memory:")
    imported = import_pack(dst, path)
    assert imported == {"unit": 2, "trajectory": 1, "relation": 1, "review": 1}
    # The review travels with its unit and still applies; the mechanism was the exporter's.
    arrived = current_reviews(dst, [dst.get_unit(lesson.id)])[lesson.id]
    assert arrived.feedback == "Say when not to." and arrived.mechanism_id is None
    restored = dst.get_unit(lesson.id)
    assert restored.status == "candidate" and restored.origin == "imported"
    assert restored.guidance == lesson.guidance
    assert dst.get_trajectory(repair_trajectory.id) == repair_trajectory
    assert dst.relations(lesson.id)[0].type == "implemented_by"
    # importing again skips what is already there
    assert import_pack(dst, path) == {"unit": 0, "trajectory": 0, "relation": 0, "review": 0}


def test_export_pack_can_filter_by_status(tmp_path):
    s = SQLiteGraphStore(":memory:")
    s.put_unit(ExperienceUnit(guidance=Lesson(text="a"), conditions=Conditions(when="x")))
    s.put_unit(
        ExperienceUnit(
            guidance=Lesson(text="b"), conditions=Conditions(when="x"), status="admitted"
        )
    )
    assert export_pack(s, tmp_path / "p.jsonl", status="admitted")["unit"] == 1
