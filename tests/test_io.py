import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from agentexp.evaluation import current_reviews
from agentexp.io.documents import DocumentError
from agentexp.io.packs import export_pack, import_pack
from agentexp.io.skills import (
    fetch_skills,
    import_skills,
    load_skill,
    skill_document,
    skills_from_bytes,
    skills_from_path,
)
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


def test_skill_with_loose_front_matter_is_still_read():
    text = b"---\nname: my-skill\ndescription: Use when: tests fail: at import\n---\nBody.\n"
    (bundle,) = skills_from_bytes(text, "SKILL.md")
    assert bundle.name == "my-skill" and bundle.description == "Use when: tests fail: at import"


def test_pack_round_trip_imports_units_as_candidates(tmp_path, repair_trajectory):
    src = SQLiteGraphStore(":memory:")
    lesson = ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies first."),
        conditions=Conditions(when="import failure"),
        evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2))],
        status="admitted",
        mechanism_id="mech_exporter",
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
    assert restored.mechanism_id is None  # the exporter's mechanism is not this library's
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


def zipped(files: dict[str, str]) -> bytes:
    buffer = BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, text in files.items():
            archive.writestr(name, text)
    return buffer.getvalue()


def test_skills_are_loaded_with_their_reference_files(tmp_path):
    folder = write_skill(tmp_path)
    (folder / "references").mkdir()
    (folder / "references" / "pip.md").write_text("Use the project's installer.", encoding="utf-8")
    (folder / "run.py").write_text("raise SystemExit", encoding="utf-8")
    write_skill(folder, "nested")
    (tmp_path / "notes.md").write_text("not part of a skill", encoding="utf-8")
    outer, inner = skills_from_path(tmp_path)
    assert outer.name == "restore-python-dependency" and outer.references == ["references/pip.md"]
    assert inner.folder == "nested" and inner.references == []
    document = skill_document(outer)
    assert document.kind == "skill" and "# references/pip.md" in document.text
    assert "installer" not in skill_document(outer, references=False).text
    [one] = skills_from_path(inner and folder / "nested" / "SKILL.md")
    assert one.folder == "nested"


def test_skills_are_read_from_archives(tmp_path):
    data = zipped({"a/SKILL.md": SKILL_MD, "a/ref.md": "More.", "../b/SKILL.md": SKILL_MD})
    [bundle] = skills_from_bytes(data, "pack.zip")
    assert bundle.location == "pack.zip/a" and bundle.references == ["ref.md"]
    with pytest.raises(DocumentError, match="no SKILL.md"):
        skills_from_bytes(zipped({"readme.md": "x"}), "pack.zip")
    with pytest.raises(DocumentError, match="zip"):
        skills_from_bytes(b"not a zip", "pack.zip")
    with pytest.raises(DocumentError):
        skills_from_path(tmp_path / "missing")


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/o/r/tree/main/skills/a",
        "https://github.com/o/r/blob/main/skills/a/SKILL.md",
    ],
)
def test_github_skills_come_from_the_repository_archive(monkeypatch, url):
    fetched = []
    data = zipped({"r-main/skills/a/SKILL.md": SKILL_MD, "r-main/skills/b/SKILL.md": SKILL_MD})

    def fetch(target, **_):
        fetched.append(target)
        return data, "application/zip"

    monkeypatch.setattr("agentexp.io.skills.fetch_bytes", fetch)
    [bundle] = fetch_skills(url)
    assert bundle.folder == "a" and bundle.location == url
    assert fetched == ["https://codeload.github.com/o/r/zip/main"]
    assert len(fetch_skills("https://github.com/o/r")) == 2


def test_a_raw_skill_url_is_read_and_a_web_page_refused(monkeypatch):
    reply = [SKILL_MD.encode(), "text/plain"]
    monkeypatch.setattr("agentexp.io.skills.fetch_bytes", lambda url, **_: tuple(reply))
    [bundle] = fetch_skills("https://example.org/skills/deps/SKILL.md")
    assert bundle.folder == "deps" and bundle.name == "restore-python-dependency"
    reply[:] = [b"<html></html>", "text/html"]
    with pytest.raises(DocumentError, match="web page"):
        fetch_skills("https://example.org/page")
