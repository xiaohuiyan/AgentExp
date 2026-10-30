"""Import skills that people wrote from their own practice (Agent Skills folders).

Authored skills are experience grounded in their authors' trajectories. They enter through
admission, not formation, and carry no recorded evidence; maintenance never rewrites them.

    uv run python examples/02_import_skills.py
"""

import tempfile
from pathlib import Path

from agentexp import Context, ExperienceLibrary

SKILLS = {
    "restore-python-dependency": """---
name: restore-python-dependency
description: Use when Python tests fail with ModuleNotFoundError in a project that declares its dependencies.
---
1. Read the import error and note the missing module.
2. Check that the module is declared in requirements.txt or pyproject.toml.
3. Install the declared dependencies into the active environment.
4. Rerun the failing import.
""",
    "release-checklist": """---
name: release-checklist
description: Use before tagging a release of a Python package.
---
1. Run the full test suite.
2. Update CHANGELOG.md.
3. Bump the version and tag.
""",
}

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for name, text in SKILLS.items():
        (root / "skills" / name).mkdir(parents=True)
        (root / "skills" / name / "SKILL.md").write_text(text, encoding="utf-8")

    with ExperienceLibrary.open(root / "exp.db") as lib:
        imported = lib.import_skills(root / "skills")
        print(f"Imported {len(imported)} authored skills as candidates")
        for d in lib.maintain().decisions:
            print(f"  {d.operation} {d.unit_id} [{d.check_level}] {d.reason}")

        guidance = lib.utilize(
            "The CI job fails: ModuleNotFoundError: No module named 'httpx'",
            context=Context(tools=["shell"]),
        )
        print(f"\n{guidance.render()}")
