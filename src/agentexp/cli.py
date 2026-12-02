"""Command line: ``agentexp --help``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated, Literal

import typer

from agentexp.io.trajectories import from_anthropic_messages, from_openai_messages
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LLM, Embedder, HashEmbedder
from agentexp.model import Outcome, Status, Trajectory

app = typer.Typer(
    help="AgentExp: form, organize, utilize, and maintain experience for LLM agents.",
    no_args_is_help=True,
)

Db = Annotated[str, typer.Option("--db", envvar="AGENTEXP_DB", help="Library file.")]
LlmSpec = Annotated[
    str | None,
    typer.Option(
        "--llm",
        envvar="AGENTEXP_LLM",
        help=(
            "glm[:model][@base_url] (default: GLM-5.4), deepseek[:model][@base_url], "
            "anthropic[:model], or openai:<model>[@base_url]. Without it, formation is heuristic."
        ),
    ),
]
EmbedderSpec = Annotated[
    str,
    typer.Option(
        "--embedder",
        envvar="AGENTEXP_EMBEDDER",
        help=(
            "hash, aliyun[:model][@base_url] (default: qwen3.7-text-embedding), "
            "zhipu[:model][@base_url] (default: embedding-3), "
            "openai:<model>[@base_url], or st:<sentence-transformers model>."
        ),
    ),
]


def _llm(spec: str | None) -> LLM | None:
    if not spec:
        return None
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider in ("glm", "glm-coding", "default"):
        from agentexp.llm.glm import DEFAULT_GLM_MODEL, GLMCodingPlanLLM

        return GLMCodingPlanLLM(model or DEFAULT_GLM_MODEL, base_url=base_url or None)
    if provider == "deepseek":
        from agentexp.llm.deepseek import DEFAULT_DEEPSEEK_MODEL, DeepSeekLLM

        return DeepSeekLLM(model or DEFAULT_DEEPSEEK_MODEL, base_url=base_url or None)
    if provider == "anthropic":
        from agentexp.llm.anthropic import AnthropicLLM

        return AnthropicLLM(model) if model else AnthropicLLM()
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(model, base_url=base_url or None)
    raise typer.BadParameter(f"unknown LLM provider {provider!r}")


def _embedder(spec: str) -> Embedder:
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider == "hash":
        return HashEmbedder()
    if provider in ("aliyun", "dashscope"):
        from agentexp.llm.aliyun import DEFAULT_ALIYUN_EMBEDDING_MODEL, AliyunEmbedder

        return AliyunEmbedder(model or DEFAULT_ALIYUN_EMBEDDING_MODEL, base_url=base_url or None)
    if provider in ("zhipu", "zhipuai", "glm"):
        from agentexp.llm.glm import DEFAULT_ZHIPU_EMBEDDING_MODEL, ZhipuEmbedder

        return ZhipuEmbedder(model or DEFAULT_ZHIPU_EMBEDDING_MODEL, base_url=base_url or None)
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatEmbedder

        return OpenAICompatEmbedder(model or "text-embedding-3-small", base_url=base_url or None)
    if provider == "st":
        from agentexp.llm.openai_compat import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
    raise typer.BadParameter(f"unknown embedder {provider!r}")


def _open(db: str, llm: str | None = None, embedder: str = "hash", **kw) -> ExperienceLibrary:
    return ExperienceLibrary.open(db, llm=_llm(llm), embedder=_embedder(embedder), **kw)


def _echo_json(data: object) -> None:
    typer.echo(json.dumps(data, indent=2, ensure_ascii=False))


@app.command()
def init(db: Db = "agentexp.db") -> None:
    """Create an empty library file."""
    _open(db).close()
    typer.echo(f"library ready: {Path(db).resolve()}")


@app.command()
def ingest(
    file: Path,
    db: Db = "agentexp.db",
    format: Annotated[
        Literal["trajectory", "openai", "anthropic"],
        typer.Option(help="trajectory JSON, or a chat transcript with tool calls."),
    ] = "trajectory",
    task: Annotated[
        str | None, typer.Option(help="Task request, if not the first user turn.")
    ] = None,
    outcome: Annotated[
        str, typer.Option(help="success, failure, partial, or unknown.")
    ] = "unknown",
    no_form: Annotated[bool, typer.Option("--no-form", help="Store without forming.")] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = "hash",
) -> None:
    """Store a trajectory and form candidate experience from it."""
    data = json.loads(file.read_text(encoding="utf-8"))
    if format == "trajectory":
        trajectory = Trajectory.model_validate(data)
    else:
        messages = data["messages"] if isinstance(data, dict) else data
        convert = from_openai_messages if format == "openai" else from_anthropic_messages
        trajectory = convert(messages, task=task, outcome=_outcome(outcome))
    with _open(db, llm, embedder) as lib:
        if no_form:
            lib.add_trajectory(trajectory)
            typer.echo(f"stored trajectory {trajectory.id}")
            return
        result = lib.form(trajectory)
    typer.echo(
        f"trajectory {trajectory.id}: {len(result.units)} candidates, "
        f"{len(result.rejected)} rejected"
    )
    for unit in result.units:
        typer.echo(f"  {unit.id}  {unit.form:<10}  {_first_line(unit.guidance_text())}")
    for unit, reason in result.rejected:
        typer.echo(f"  rejected {unit.form}: {reason}")
    typer.echo("run `agentexp maintain` to decide which candidates to admit")


@app.command()
def maintain(
    db: Db = "agentexp.db",
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Show the plan only.")] = False,
    llm: LlmSpec = None,
    embedder: EmbedderSpec = "hash",
) -> None:
    """Admit, consolidate, refine, and retire experience."""
    with _open(db, llm, embedder) as lib:
        plan = lib.maintain(dry_run=dry_run)
    for d in plan.decisions:
        target = f" -> {d.target_id}" if d.target_id else ""
        typer.echo(f"{d.operation:<7} {d.unit_id}{target}  [{d.check_level}]  {d.reason}")
    typer.echo(json.dumps(plan.summary()) if plan.decisions else "nothing to do")
    if dry_run:
        typer.echo("dry run: nothing changed")


@app.command()
def audit(
    db: Db = "agentexp.db",
    queries: Annotated[
        Path | None,
        typer.Option(
            "--queries",
            help="Task requests, one per line or JSONL with a task/prompt/query field. "
            "Use requests held out from formation.",
        ),
    ] = None,
    embedder: EmbedderSpec = "hash",
) -> None:
    """List over-long, case-bound, and unreachable units (advisory; changes nothing)."""
    with _open(db, embedder=embedder) as lib:
        findings = lib.audit(_read_queries(queries) if queries else ())
    for f in findings:
        typer.echo(f"{f.kind:<11} {f.unit_id}  {f.detail}")
    if not findings:
        typer.echo("no findings")


@app.command()
def search(
    query: str,
    db: Db = "agentexp.db",
    limit: int = 10,
    embedder: EmbedderSpec = "hash",
) -> None:
    """Show what retrieval finds for a request (records no usage)."""
    with _open(db, embedder=embedder) as lib:
        hits = lib.search(query, limit=limit)
    for c in hits:
        typer.echo(
            f"{c.unit.id}  {c.unit.form:<10}  {c.score:.4f}  {_first_line(c.unit.guidance_text())}"
            + ("" if c.source == "match" else f"  ({c.source})")
        )
    if not hits:
        typer.echo("no matching experience")


@app.command()
def show(unit_id: str, db: Db = "agentexp.db") -> None:
    """Print a unit with its history, relations, and usage counts."""
    from agentexp.integrations.mcp_server import ExperienceTools

    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        _echo_json(ExperienceTools(lib).show(unit_id))


@app.command("list")
def list_units(
    db: Db = "agentexp.db",
    status: Annotated[str | None, typer.Option(help="candidate, admitted, retired, ...")] = None,
) -> None:
    """List units."""
    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        units = lib.units(status=_status(status) if status else None)
    for u in units:
        typer.echo(f"{u.id}  {u.status:<9}  {u.form:<10}  {_first_line(u.guidance_text())}")


@app.command("import-skills")
def import_skills_command(path: Path, db: Db = "agentexp.db") -> None:
    """Import Agent Skills folders (SKILL.md) as authored candidates."""
    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        units = lib.import_skills(path)
    typer.echo(f"imported {len(units)} authored skills as candidates; run `agentexp maintain`")


@app.command()
def export(path: Path, db: Db = "agentexp.db", status: str = "admitted") -> None:
    """Export units, cited trajectories, and relations as a JSONL pack."""
    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        _echo_json(lib.export_pack(path, status=_status(status)))


@app.command("import-pack")
def import_pack_command(path: Path, db: Db = "agentexp.db") -> None:
    """Import a JSONL pack; its units re-enter as candidates."""
    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        typer.echo(json.dumps(lib.import_pack(path)))


@app.command()
def stats(db: Db = "agentexp.db") -> None:
    """Counts by status and form, and what consultation, formation, and maintenance spent."""
    with ExperienceLibrary.open(db, embedder=_stored_embedder(db)) as lib:
        costs = {kind: cost.model_dump() for kind, cost in lib.costs().items()}
        _echo_json({**lib.stats(), "costs": costs})


@app.command()
def reindex(db: Db = "agentexp.db", embedder: EmbedderSpec = "hash") -> None:
    """Re-embed index keys with another embedder."""
    with _open(db, embedder=embedder, reindex=True) as lib:
        typer.echo(f"reindexed {lib.reindex()} units with {lib.embedder.name}")


@app.command()
def mcp(
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = "hash",
    no_auto_maintain: Annotated[
        bool, typer.Option("--no-auto-maintain", help="Leave candidates for `agentexp maintain`.")
    ] = False,
) -> None:
    """Serve the library to MCP clients over stdio."""
    from agentexp.integrations.mcp_server import create_server

    lib = _open(db, llm, embedder)
    create_server(lib, auto_maintain=not no_auto_maintain).run("stdio")


@app.command()
def ui(
    db: Db = "agentexp.db",
    llm: LlmSpec = None,
    embedder: EmbedderSpec = "hash",
    host: Annotated[str, typer.Option(help="Interface to bind; keep it local.")] = "127.0.0.1",
    port: Annotated[int, typer.Option(help="Port to serve on.")] = 8765,
) -> None:
    """Serve the web UI: compare answers with and without experience side by side, and
    inspect formation, the library, retrieval, and maintenance."""
    if not llm:
        raise typer.BadParameter(
            "the web UI compares a real model's answers; pass --llm, for example --llm deepseek "
            "or --llm anthropic, with the provider's API key in the environment",
            param_hint="--llm",
        )
    try:
        import uvicorn

        from agentexp.web import create_app
    except ImportError as exc:
        raise typer.BadParameter('the web UI needs: pip install "agentexp[ui]"') from exc
    if host not in ("127.0.0.1", "localhost", "::1"):
        typer.echo(
            f"warning: serving on {host}; the UI has no authentication and can spend your "
            "API credits",
            err=True,
        )
    model = _llm(llm)
    lib = ExperienceLibrary.open(db, llm=model, embedder=_embedder(embedder))
    typer.echo(f"AgentExp UI on http://{host}:{port}  (library {db}, model {llm})")
    uvicorn.run(create_app(lib, model, provider=llm.split(":", 1)[0]), host=host, port=port)


def _stored_embedder(db: str) -> Embedder:
    """Commands that do not search reuse whatever embedder name the library recorded."""
    from agentexp.store.sqlite import SQLiteGraphStore

    store = SQLiteGraphStore(db)
    name = store.get_meta("embedder")
    store.close()
    return HashEmbedder() if name in (None, "hash") else _NamedEmbedder(name)


class _NamedEmbedder:
    """Placeholder that satisfies the embedder check for commands that never embed."""

    def __init__(self, name: str) -> None:
        self.name = name

    def embed(self, texts):  # pragma: no cover - never called by these commands
        raise RuntimeError("this command does not embed; pass --embedder to commands that do")


def _read_queries(path: Path) -> list[str]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = line
        if isinstance(row, dict):
            row = row.get("task") or row.get("prompt") or row.get("query") or ""
        queries.append(str(row).strip())
    return [q for q in queries if q]


def _first_line(text: str, n: int = 90) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    return line if len(line) <= n else line[: n - 3] + "..."


def _outcome(value: str) -> Outcome:
    if value not in ("success", "failure", "partial", "unknown"):
        raise typer.BadParameter("outcome must be success, failure, partial, or unknown")
    return value  # type: ignore[return-value]


def _status(value: str) -> Status:
    allowed = ("candidate", "deferred", "admitted", "rejected", "retired")
    if value not in allowed:
        raise typer.BadParameter(f"status must be one of {', '.join(allowed)}")
    return value  # type: ignore[return-value]


if __name__ == "__main__":  # pragma: no cover
    app()
