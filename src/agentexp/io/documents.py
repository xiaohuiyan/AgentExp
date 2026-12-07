"""Read articles and papers so experience can be learned from them.

A document is written-down practice: what other people did and found. Reading it is itself
an episode, so a document enters the library as a *reading trajectory*: one step per passage,
with the passage text as the observation. Experience learned from it cites passage spans like
any other evidence, and the formation and support checks apply unchanged. What it does not
carry is an observed outcome: nothing learned from reading has been seen to work yet.
"""

from __future__ import annotations

import re
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from agentexp.model import Step, Trajectory

DocumentKind = Literal["text", "markdown", "pdf", "html", "skill"]
DOCUMENT_TAG = "document"
DOCUMENT_EXTENSIONS: tuple[str, ...] = (".txt", ".md", ".markdown", ".pdf", ".html", ".htm")
MAX_FETCH_BYTES = 20 * 1024 * 1024


class DocumentError(ValueError):
    """The document could not be read."""


class ReadLimitError(DocumentError):
    """The document needs more model calls to read than allowed."""

    def __init__(self, needed: int, limit: int) -> None:
        super().__init__(
            f"the document needs {needed} model calls to read (limit {limit}); "
            f"raise the limit to at least {needed} or pass a shorter excerpt"
        )
        self.needed = needed
        self.limit = limit


@dataclass
class Document:
    title: str
    text: str
    source: str | None = None
    kind: DocumentKind = "text"


# --- reading ------------------------------------------------------------------------------


def read_text(text: str, title: str | None = None, source: str | None = None) -> Document:
    text = _normalize(text)
    if not text.strip():
        raise DocumentError("the document is empty")
    kind: DocumentKind = "markdown" if re.search(r"^#{1,6}\s", text, re.MULTILINE) else "text"
    return Document(title=title or _first_line(text), text=text, source=source, kind=kind)


def read_bytes(
    data: bytes, filename: str, title: str | None = None, source: str | None = None
) -> Document:
    """Read an uploaded file by its extension: ``.pdf``, ``.html``/``.htm``, else text."""
    suffix = Path(filename).suffix.lower()
    source = source or filename
    if suffix == ".pdf":
        doc = read_pdf(data, title=title, source=source)
    elif suffix in (".html", ".htm"):
        doc = read_html(decode(data), title=title, source=source)
    else:
        doc = read_text(decode(data), title=title, source=source)
        if not title and not re.match(r"#\s", doc.text):  # no leading heading to name it
            doc.title = Path(filename).stem
    return doc


def read_file(path: str | Path, title: str | None = None) -> Document:
    path = Path(path)
    return read_bytes(path.read_bytes(), path.name, title=title, source=path.as_posix())


def _normalize_extensions(extensions: Sequence[str]) -> set[str]:
    normalized: set[str] = set()
    for ext in extensions:
        item = ext.strip().lower()
        if not item:
            continue
        if not item.startswith("."):
            item = f".{item}"
        normalized.add(item)
    return normalized


def discover_documents(
    path: str | Path,
    *,
    recursive: bool = True,
    extensions: Sequence[str] = DOCUMENT_EXTENSIONS,
) -> list[Path]:
    """Find readable document files under ``path`` (or ``[path]`` if a matching file).
    Skips hidden files and directories (names starting with ``.``). Returns sorted paths."""
    root = Path(path).expanduser()
    if not root.exists():
        raise DocumentError(f"path does not exist: {path}")
    allowed = _normalize_extensions(extensions)
    if not allowed:
        raise DocumentError("at least one file extension is required")
    if root.is_file():
        return [root] if root.suffix.lower() in allowed else []
    if not root.is_dir():
        raise DocumentError(f"path is neither a file nor a directory: {path}")
    candidates = root.rglob("*") if recursive else root.iterdir()
    found: list[Path] = []
    for entry in candidates:
        if not entry.is_file():
            continue
        rel_parts = entry.relative_to(root).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if entry.suffix.lower() in allowed:
            found.append(entry)
    found.sort(key=lambda p: p.as_posix().casefold())
    return found


def read_pdf(data: bytes, title: str | None = None, source: str | None = None) -> Document:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise DocumentError('reading PDF needs: pip install "agentexp[docs]"') from exc
    try:
        reader = PdfReader(BytesIO(data))
        pages = [page.extract_text() or "" for page in reader.pages]
        meta_title = (reader.metadata.title if reader.metadata else None) or None
    except Exception as exc:  # pypdf raises many kinds of errors on malformed files
        raise DocumentError(f"could not read the PDF: {exc}") from exc
    text = _normalize(_join_pdf_lines("\n\n".join(pages)))
    if not text.strip():
        raise DocumentError("the PDF has no extractable text (a scanned PDF needs OCR first)")
    return Document(
        title=title or (str(meta_title).strip() if meta_title else "") or _first_line(text),
        text=text,
        source=source,
        kind="pdf",
    )


def read_html(html: str, title: str | None = None, source: str | None = None) -> Document:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    text = _normalize(parser.text())
    if not text.strip():
        raise DocumentError("the page has no readable text")
    return Document(
        title=title or parser.title.strip() or _first_line(text),
        text=text,
        source=source,
        kind="html",
    )


def fetch_url(
    url: str,
    title: str | None = None,
    *,
    timeout: float = 30.0,
    max_bytes: int = MAX_FETCH_BYTES,
) -> Document:
    """Fetch an article or paper over http(s). An arXiv abstract page is fetched as its PDF."""
    data, content_type = fetch_bytes(
        _arxiv_pdf(url.strip()), timeout=timeout, max_bytes=max_bytes
    )
    if "pdf" in content_type or data[:5] == b"%PDF-":
        return read_pdf(data, title=title, source=url)
    if "html" in content_type or b"<html" in data[:2048].lower():
        return read_html(decode(data), title=title, source=url)
    return read_text(decode(data), title=title, source=url)


def fetch_bytes(
    url: str, *, timeout: float = 30.0, max_bytes: int = MAX_FETCH_BYTES
) -> tuple[bytes, str]:
    """The body and content type of an http(s) URL, refused beyond ``max_bytes``."""
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise DocumentError("only http and https URLs can be fetched")
    request = urllib.request.Request(url.strip(), headers={"User-Agent": "agentexp"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            content_type = (response.headers.get("Content-Type") or "").lower()
            data = response.read(max_bytes + 1)
    except OSError as exc:
        raise DocumentError(f"could not fetch {url}: {exc}") from exc
    if len(data) > max_bytes:
        raise DocumentError(f"the document is larger than {max_bytes // (1024 * 1024)} MB")
    return data, content_type


def _arxiv_pdf(url: str) -> str:
    m = re.match(r"https?://(?:www\.)?arxiv\.org/abs/([^?#]+)", url)
    return f"https://arxiv.org/pdf/{m.group(1)}" if m else url


# --- segmenting ---------------------------------------------------------------------------

_HEADING = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


def segment(text: str, max_chars: int = 1200) -> list[tuple[str, str]]:
    """Split a document into passages of at most about ``max_chars`` characters, each with
    the path of Markdown headings it falls under. Paragraphs are kept whole where they fit."""
    passages: list[tuple[str, str]] = []
    headings: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            passages.append((" > ".join(headings), "\n\n".join(buffer)))
            buffer.clear()

    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if not block:
            continue
        first, _, rest = block.partition("\n")
        heading = _HEADING.match(first)
        if heading:
            flush()
            level = len(heading.group(1))
            headings[level - 1 :] = [heading.group(2)]
            block = rest.strip()
            if not block:
                continue
        for piece in _split_long(block, max_chars):
            if buffer and sum(len(b) + 2 for b in buffer) + len(piece) > max_chars:
                flush()
            buffer.append(piece)
    flush()
    return passages


def _split_long(block: str, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    # CJK sentence ends are not followed by a space, so they split without one.
    sentences = [s for s in re.split(r"(?<=[.!?])\s+|(?<=[。！？])\s*", block) if s]
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        while len(sentence) > max_chars:  # no sentence boundary: cut hard
            if current:
                pieces.append(current)
                current = ""
            pieces.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        joiner = "" if current.endswith(("。", "！", "？")) else " "
        if current and len(current) + len(joiner) + len(sentence) > max_chars:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current}{joiner}{sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def to_trajectory(
    document: Document,
    *,
    task_family: str | None = None,
    project: str | None = None,
    max_chars: int = 1200,
) -> Trajectory:
    """The reading trajectory: one step per passage. Its outcome is unknown, since reading
    shows what the author reports, not what happens when an agent acts on it."""
    passages = segment(document.text, max_chars=max_chars)
    if not passages:
        raise DocumentError("the document is empty")
    steps = [
        Step(action=f"read: {path} ¶{i}" if path else f"read: ¶{i}", observation=passage)
        for i, (path, passage) in enumerate(passages)
    ]
    return Trajectory(
        task=f"Read: {document.title}",
        steps=steps,
        outcome="unknown",
        environment={
            "document": {
                "title": document.title,
                "source": document.source,
                "kind": document.kind,
            }
        },
        task_family=task_family,
        project=project,
        tags=[DOCUMENT_TAG],
    )


def is_reading(trajectory: Trajectory) -> bool:
    return DOCUMENT_TAG in trajectory.tags


def document_info(trajectory: Trajectory) -> dict[str, str | None] | None:
    info = trajectory.environment.get("document") if is_reading(trajectory) else None
    return info if isinstance(info, dict) else None


def section_path(step: Step) -> str:
    """The heading path of a passage step (``"A > B"``), empty when it has none."""
    return step.action.removeprefix("read:").rsplit("¶", 1)[0].strip()


def passage_section(trajectory: Trajectory, index: int) -> str:
    """The section a passage belongs to, without the document's own title: what the passage
    is about, as opposed to which document it is in. Empty when the passage has no heading
    below the title."""
    info = document_info(trajectory) or {}
    title = str(info.get("title") or "").strip()
    parts = [p for p in section_path(trajectory.steps[index]).split(" > ") if p.strip()]
    if parts and parts[0].strip() == title:
        parts = parts[1:]
    return " > ".join(parts)


# --- helpers ------------------------------------------------------------------------------


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t\f\v]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _join_pdf_lines(text: str) -> str:
    """PDF extraction breaks lines mid-sentence; join them, keeping blank-line paragraphs and
    de-hyphenating words split across lines."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


def _first_line(text: str) -> str:
    line = next((x.strip().lstrip("# ").strip() for x in text.splitlines() if x.strip()), "")
    return line[:120] or "Untitled document"


def decode(data: bytes) -> str:
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


class _TextExtractor(HTMLParser):
    """Visible text of a page, with headings kept as Markdown so passages know their section."""

    _SKIP = {"script", "style", "nav", "header", "footer", "noscript", "svg", "form", "aside"}
    _BLOCK = {"p", "div", "section", "article", "li", "br", "tr", "pre", "blockquote", "figcaption"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False
        self._heading: int | None = None

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP:
            self._skip += 1
        elif tag == "title":
            self._in_title = True
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading = int(tag[1])
            self.parts.append(f"\n\n{'#' * self._heading} ")
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP:
            self._skip = max(0, self._skip - 1)
        elif tag == "title":
            self._in_title = False
        elif re.fullmatch(r"h[1-6]", tag):
            self._heading = None
            self.parts.append("\n\n")
        elif tag in self._BLOCK:
            self.parts.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(re.sub(r"\s+", " ", data))

    def text(self) -> str:
        return re.sub(r"[ \t]*\n[ \t]*", "\n", "".join(self.parts))
