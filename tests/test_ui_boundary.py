"""The library never needs the web UI: only ``agentexp ui`` imports ``agentexp.web``, and the
rest of the package imports with FastAPI and uvicorn absent."""

import ast
import subprocess
import sys
from pathlib import Path

import agentexp

PACKAGE = Path(agentexp.__file__).parent


def _imports_web(node: ast.AST) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name == "agentexp.web" or a.name.startswith("agentexp.web.") for a in node.names)
    if isinstance(node, ast.ImportFrom):
        module = node.module or ""
        if node.level == 0:
            return module == "agentexp.web" or module.startswith("agentexp.web.") or (
                module == "agentexp" and any(a.name == "web" for a in node.names)
            )
        return module == "web" or module.startswith("web.")
    return False


def test_only_the_ui_command_imports_the_web_package():
    offenders = []
    for path in sorted(PACKAGE.rglob("*.py")):
        rel = path.relative_to(PACKAGE).as_posix()
        if rel.startswith("web/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        allowed: set[int] = set()
        if rel == "cli.py":  # `agentexp ui` imports the app lazily, inside the command
            for fn in ast.walk(tree):
                if isinstance(fn, ast.FunctionDef) and fn.name == "ui":
                    allowed |= {id(n) for n in ast.walk(fn)}
        offenders += [
            f"{rel}:{n.lineno}" for n in ast.walk(tree) if _imports_web(n) and id(n) not in allowed
        ]
    assert not offenders, f"the library imports agentexp.web: {offenders}"


def test_library_imports_without_ui_dependencies():
    lib_modules = sorted(
        "agentexp." + ".".join(p.relative_to(PACKAGE).with_suffix("").parts).removesuffix(".__init__")
        for p in PACKAGE.rglob("*.py")
        if not p.relative_to(PACKAGE).as_posix().startswith(("web/", "integrations/"))
        and p.name != "__main__.py"
    )
    script = f"""
import importlib, sys
for blocked in ("fastapi", "uvicorn", "starlette"):
    sys.modules[blocked] = None  # any import of these raises ImportError
for name in {lib_modules!r}:
    importlib.import_module(name)
from typer.testing import CliRunner
from agentexp.cli import app
assert CliRunner().invoke(app, ["--help"]).exit_code == 0
loaded = sorted(m for m in sys.modules if m == "agentexp.web" or m.startswith("agentexp.web."))
assert not loaded, loaded
"""
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
