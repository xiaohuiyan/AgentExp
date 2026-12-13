"""Dotenv parsing shared by CLI startup and the web settings page."""

import os
import re
from pathlib import Path

ASSIGNMENT = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def _unquote(text: str) -> str:
    text = text.strip()
    if text[:1] == "'":
        return text[1:].partition("'")[0]
    if text[:1] == '"':
        quoted = re.match(r'"((?:\\.|[^"\\])*)"', text)
        return re.sub(r"\\(.)", r"\1", quoted.group(1)) if quoted else text[1:]
    return re.split(r"\s+#", text)[0].strip()


def load_env(path: str | Path, *, names: set[str] | None = None) -> list[str]:
    """Load nonempty values from a dotenv file, optionally limited to known names.

    Existing environment values win. Within the file the last assignment wins.
    """
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    found: dict[str, str] = {}
    for line in lines:
        match = ASSIGNMENT.match(line)
        if match and (names is None or match.group(1) in names):
            found[match.group(1)] = _unquote(match.group(2))
    loaded = [name for name, value in found.items() if value and not os.environ.get(name)]
    os.environ.update({name: found[name] for name in loaded})
    return loaded
