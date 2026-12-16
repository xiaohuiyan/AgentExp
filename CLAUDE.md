# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

AgentExp is an experience library for LLM agents and the reference implementation of the survey
*From Trajectories to Experience* (PDF in `docs/agentExp-paper.pdf`). Module boundaries and
terminology follow the survey. **`docs/design.md` is the spec**: it fixes the concepts, data
model, module boundaries, and invariants. When code and design.md disagree, fix one of them in the
same change — do not let them drift. Each package under `src/agentexp/` has a `README.md`
summarizing its part of design.md; update it in the same change too.

## Commands

```bash
uv sync --extra all                         # install with anthropic/openai/mcp extras + dev group
uv run pytest                               # full suite (offline, no API keys needed)
uv run pytest tests/test_utilization.py     # one file
uv run pytest tests/test_store.py -k rollback   # one test by name
uv run ruff check                           # lint (line length 100, rules E,F,I,B,UP,SIM)
uv run python examples/01_quickstart.py     # offline end-to-end run
uv run agentexp --help                      # CLI (entry point: agentexp.cli:app, Typer)
```

CI (`.github/workflows/ci.yml`) runs `ruff check` and `pytest` on Ubuntu and Windows, Python
3.11–3.13 — keep paths and file handling Windows-safe.

## Architecture

`ExperienceLibrary` (`src/agentexp/library.py`) is the facade over a `GraphStore` and four
lifecycle packages, mapping the survey's closed loop:

- `formation/` — `form(trajectory)` → **candidate** units only (precedent / lesson / procedure /
  corrective formers; `checks.py` enforces grounding, target `goal`, and required conditions).
- `organization/` — index keys (goal, source task, conditions, error symptoms, guidance text)
  and typed relations. Flat/tree/graph patterns are retrieval strategies over **one** typed
  property graph, not separate stores.
- `utilization/` — triggers → retrieval (hybrid lexical+vector, relation expansion) → selection
  (condition filtering against `Context`, ranking, budgets; optional LLM `Judge`, which also lists
  the request's decision points and attaches each unit to one) → adaptation (`DirectUse` by
  default, rendering guidance under those points; design.md §1) → `SituatedGuidance`.
  `Episode` (in library.py) wraps an agent loop, `frozen` or `closed_loop`.
  `Context.project` scopes a request: the project's units rank first, then general units (no
  project), then other projects' (`scope_weights`; scope ranks, never excludes).
- `maintenance/` — admission, consolidation, refinement, retirement, all versioned; also
  level abstraction (`abstraction.py`): formed units are `level=1`, and a level n+1 unit is
  distilled from related level n units, which stay and `specializes` it. Duplicates, merges,
  and regions stay within one level.
- `store/` — `GraphStore` protocol; `SQLiteGraphStore` is the default (JSON payloads, FTS5,
  numpy cosine search, nested transactions via savepoints). `":memory:"` in tests.
- `model.py` — all pydantic v2 records: `Trajectory`, `ExperienceUnit` (`E = <goal, guidance,
  conditions, evidence, reliability>`), `Relation`, etc.
- `llm/` — small `LLM` / `Embedder` protocols with Anthropic and OpenAI-compatible
  implementations, plus deterministic `ScriptedLLM` used by tests. No embedder (`"bm25"`) is
  a library's default: retrieval is BM25 over index keys (`text.py` tokenizes, segmenting CJK
  text). The CLI and web UI default to `auto` (`specs.resolve_embedder_spec`): the library's
  recorded embedder, else Qwen (`aliyun`) when `DASHSCOPE_API_KEY` is set, else bm25.
- `mechanism.py` — the learning mechanism's id (hash of the library configuration plus
  lifecycle source), registry with provenance in store meta, stamped on formed units, history,
  and usage. Any edit under formation/maintenance/organization/utilization changes the id.
- `cost.py` — `meter()` scopes; all LLM calls must go through `llm.base.complete` /
  `complete_json` and embeddings through `llm.base.embed`, or they escape cost accounting.
- `search/` — optional web search (`WebSearch` protocol, `TavilySearch`), outside the
  lifecycle: results go into the prompt next to guidance, never into units or usage; every
  search goes through `search.web_search` (metered). design.md §14.
- `io/` — Agent Skills (`SKILL.md`) import, JSONL packs, OpenAI/Anthropic transcript →
  `Trajectory`. Imports bypass formation but still enter as candidates.
- `integrations/mcp_server.py` — `agentexp mcp` serving `exp_consult`, `exp_feedback`,
  `exp_record_trajectory`, `exp_propose`, `exp_show`.
- `web/` — `agentexp ui`: FastAPI app (`app.py`, one lock serializes library access), serving
  `Runtime` (`runtime.py`), plus a static single page (`static/`, no build step; zh/en strings
  in `i18n.js`). Sessions and projects live in the library. **Leaf layer**: nothing outside
  `web/` imports it except the lazy import in `cli.py`'s `ui` command
  (`tests/test_ui_boundary.py`); code the CLI and UI share goes in the library —
  `settings.py` (`settings.yaml`, `.env` keys, `build_llm`, `default_factory`) and `agent.py`
  (`AnswerAgent`). See `src/agentexp/web/README.md`; tests in `tests/test_web.py`.
- `evaluation/` — survey §7: intrinsic quality (§7.2, `IntrinsicQualityEvaluator`), process
  (§7.3, `process.py`), and downstream protocols (§7.4–7.5, `downstream.py`), design.md §12.
  `quality.assess` (`ExperienceLibrary.assess`) is the one quality entry: the model's review
  (`review.py`, `Review` records keyed by a content hash, never written onto units), structural
  diagnostics (`diagnostics.py`: long / case-bound / unreachable), and the §7.2 audit against a
  `QualityReference`, side by side with no composite score. Assessing changes no unit.
  Protocols run each condition on `ExperienceLibrary.fork()` and only learn after scoring; an
  evaluated agent must not change the library.

### Invariants (enforced by tests; see design.md §2)

1. Formation only proposes: `form()` returns `status="candidate"`; only maintenance changes status.
2. Retrieval is not use: usage events count retrieved / selected / supplied / applied separately;
   only *applied* + outcome feeds utility. Reliability (on the unit) ≠ utility (usage stats keyed
   by unit, executor, task_family).
3. Adaptation is ephemeral: `utilize()` never writes a unit.
4. Evidence refs must point to existing step spans; rewritten content is `derived=True`.
5. Newly formed candidates without a target `goal` or applicability conditions are rejected.
6. Every maintenance update writes append-only history and can be rolled back; retirement is soft.
   The only exception is an explicit `purge()` of a retired/rejected unit, which leaves a tombstone.
7. With `protect_authored=True`, `human_authored` units may be retired but never rewritten.

Further rules from design.md worth keeping in mind when editing utilization:
- LLM-backed formers/judges validate structured output; malformed output yields nothing rather
  than a guess. A failed `Judge` supplies nothing.
- Rewrites (judge or adapter) may only remove, bind to entities the request names, and reorder;
  over-long rewrites are discarded, not truncated.
- Decision points lead coverage only when the query brought them (`Query.points`): points the
  judge lists alone stay on `Selection.points` and `GuidanceItem.point` but are not rendered as
  a list. Rendered points are an unnumbered checklist, never an outline the answer can copy.
- Rendered guidance omits unit ids (they leak into agent output).

## Tests

`tests/conftest.py` builds fixtures from the survey's running example (a missing-dependency
import failure: `repair_trajectory`, `failed_attempt`, in-memory `store`); `tests/helpers.py`
has unit builders (no embedder by default); `FakeEmbedder` there covers the vector path.
Tests use `ScriptedLLM` for any LLM-backed path — keep the suite offline.
