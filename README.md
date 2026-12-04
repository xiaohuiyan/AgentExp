# AgentExp

**English** | [简体中文](README.zh-CN.md)

**An experience library for LLM agents — from trajectories to experience.**

An agent that resolved a problem in one episode often repeats the same diagnostic detour in
the next. AgentExp keeps what the agent learned and supplies it when it applies: it forms
experience from task trajectories, stores it as a typed graph, hands the agent situated
guidance for the current decision, and maintains the library as new evidence arrives.

AgentExp is the reference implementation of the survey
[*From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*](https://www.preprints.org/manuscript/202610.0937)
([paper list](https://github.com/xiaohuiyan/awesome-experience-driven-agents)). Its data
model and module boundaries follow the survey's framework, so the library can also serve as a
testbed for the mechanisms the survey compares.

> Status: pre-release (`0.1.0.dev0`). The API may change before 0.1.

## Install

```bash
pip install agentexp            # core: embedded SQLite graph store, no external services
pip install "agentexp[all]"     # + Anthropic, OpenAI-compatible, and MCP integrations
```

Python 3.11+.

## Quickstart

```python
from agentexp import Context, ExperienceLibrary, Step

lib = ExperienceLibrary.open("exp.db")

# 1. Formation: propose candidate experience from a finished trajectory.
lib.form(trajectory)            # a Trajectory, or Trajectory.from_openai_messages(...)

# 2. Maintenance: decide what to admit (and consolidate, refine, retire).
lib.maintain()

# 3. Utilization: situated guidance for the current decision, or nothing.
guidance = lib.utilize(
    "Make the failing tests pass",
    history=[Step(action="run: pytest", error="ModuleNotFoundError: No module named 'yaml'")],
    context=Context(permissions=["read_env"]),
)
prompt_block = guidance.render()   # put this in the agent's context

# 4. Report what the agent actually followed and how the episode ended.
lib.record_outcome(guidance.usage_id, outcome="success", applied=guidance.unit_ids()[:1])
```

[`examples/01_quickstart.py`](examples/01_quickstart.py) runs this end to end, offline, on
the survey's running example. Because the agent in it may only read the environment, it
receives the diagnosis but not the installation procedure.

For an agent loop, `Episode` records the steps, links consultations to the outcome, and in
closed-loop mode forms and maintains experience when the episode ends:

```python
with lib.episode(task, context, mode="closed_loop") as ep:   # or mode="frozen"
    g = ep.maybe_consult()                 # fires at start, after errors, on loops, before rm -rf ...
    ...                                    # run the agent; ep.record(Step(...)) each step
    # g = ep.revise(g, "...")              # optional budgeted revision if g does not fit
    ep.mark_applied(g.unit_ids())          # what the agent actually followed
    ep.finish("success")
```

## Concepts

An **experience unit** is `E = <g, c, e, r>`:

| Dimension | Field | Question it answers |
|---|---|---|
| guidance `g` | `guidance` | What should the agent do, avoid, check, or consult? |
| applicability conditions `c` | `conditions` | When does it apply? Keyed conditions (`tool:`, `permission:`, `fact:`, `executor:`) are checked automatically. |
| execution evidence `e` | `evidence` | Which trajectory segments support it, and which contradict it? |
| reliability evaluation `r` | `reliability` | How strong is that support, and how uncertain? |

Guidance takes one of three forms: a **precedent** (a trajectory segment to consult), a
**lesson** (a conditional statement), or a **procedure** (reusable steps or code).
Reliability is stored on the unit; **utility** — whether using it pays off for a given
executor — is estimated separately from usage records.

The library separates the survey's four lifecycle functions:

| Function | Package | Calls |
|---|---|---|
| Formation | [`agentexp.formation`](src/agentexp/formation/README.md) | `lib.form()`; precedent, corrective, procedure, reflective, contrastive, and generalizing formers; `lib.learn_from_document()` reads an article or paper |
| Organization | [`agentexp.organization`](src/agentexp/organization/README.md) | automatic: index keys and typed relations |
| Utilization | [`agentexp.utilization`](src/agentexp/utilization/README.md) | `lib.utilize()`: triggering, selection, adaptation, application |
| Maintenance | [`agentexp.maintenance`](src/agentexp/maintenance/README.md) | `lib.maintain()`: admission, consolidation, refinement, retirement |

Supporting packages: [`store`](src/agentexp/store/README.md) (the graph store),
[`llm`](src/agentexp/llm/README.md) (models and embedders),
[`io`](src/agentexp/io/README.md) (transcripts, documents, skills, packs),
[`integrations`](src/agentexp/integrations/README.md) (MCP server),
[`search`](src/agentexp/search/README.md) (web search),
[`evaluation`](src/agentexp/evaluation/README.md) (survey §7), and
[`web`](src/agentexp/web/README.md) (the web UI). Each package's README says what it does and
where its spec is in [docs/design.md](docs/design.md).

### What the library guarantees

- **Formation only proposes.** New experience is a candidate until maintenance admits it.
- **Retrieval is not use.** Each consultation records which units were retrieved, selected,
  supplied, and — when the agent reports it — applied. Only applied units with an outcome
  count toward utility.
- **Adaptation writes nothing.** Situated guidance is for the current decision; turning an
  in-episode correction into experience goes through formation and maintenance.
- **Fit is checked, not assumed.** A unit whose essential condition is contradicted (say, an
  installation procedure in a read-only environment) is excluded; unresolved conditions are
  passed on as checks for the agent, or judged by a model (below).
- **Every change is versioned.** Maintenance plans before it writes (`dry_run=True`), records
  the check behind each decision (support, paired comparison, or collection-level test), and
  any unit can be rolled back. Human-authored skills are never rewritten.

### Judged selection, adaptation, and reminders

Matching tells what a request is about, not whether a unit holds for it. With a `Judge`, one
model call reads the retrieved pool against the request, keeps only the units whose
conditions hold (possibly none), and restates them for it: removing what does not bear on
the request, binding abstract references to entities the request names, reordering, and
adding nothing. If the call fails, nothing is supplied.

```python
from agentexp.llm.anthropic import AnthropicLLM
from agentexp.utilization import Judge

lib = ExperienceLibrary.open(
    "exp.db",
    selector_options={"judge": Judge(AnthropicLLM(), limit=3), "max_units": 8},
)
guidance = lib.utilize(task, history, context, subgoal="resolve the yaml parse error")
system_block = guidance.render()          # once, ahead of the work
tail = guidance.render_reminders()        # append to the end of every later request
```

Retrieval lets the subgoal and observed symptoms decide; the task, which every consultation
of an episode shares, counts at half weight. Selection drops units below `min_relevance`,
ranks by per-executor observed gain once enough episodes exist, and removes identically
worded duplicates at delivery. Delivery stops at `max_units` and `max_chars`; only the
top-ranked unit carries its decision reasoning ("How to decide") by default
(`reasoning_units=1`; `None` for all), and the rest are delivered condensed, without it, so
the budget reaches the units for the other situations a task spans. A unit that does not fit
in full is condensed before it is skipped. A unit's optional `reminder` is for habits the
agent must keep applying turn after turn, which guidance placed ahead of the work does not
hold. Usage events record each supplied unit's version and the adapted or condensed text the
agent read. Experience
and reviews are written in Chinese by default; pass `language="en"` to `ExperienceLibrary.open()`
for English.

`lib.assess(queries=held_out)` (or `agentexp assess --queries held_out.jsonl`) reads
experience quality three ways, side by side: structural diagnostics (over-long units, units
bound to their source case or to a held-out query, units no query brings into the candidate
pool), the model's review (`review="missing"`: 1-5 scores and feedback per unit, stored apart
from the units), and the survey §7.2 audit against a reference you declare (`reference=`).
It changes no unit. Disuse is a reason to check a unit's index keys, not to retire it.

### Projects

A project groups the work done in one place (a repository, a service) and the experience
learned there. Trajectories made in a project, and the units formed from them, carry its id;
units without one are *general*. A consultation in a project ranks that project's units first,
then general units, then other projects' (`scope_weights`, default 1.0 / 0.85 / 0.6). Scope
only weighs the ranking; it never excludes a unit.

```python
api = lib.create_project("billing-api", description="the billing service")
guidance = lib.utilize(task, history, Context(project=api.id))
lib.set_project(unit_id, None)      # make a unit general (versioned, can be rolled back)
```

### Learning from documents

`lib.learn_from_document(read_file("paper.pdf"), focus="a coding agent")` (`read_file` is in
`agentexp.io.documents`; on the command line, `agentexp read`) has a model read an article or
paper in windows and keep only guidance an agent can act on. Each unit cites its passages and quotes one verbatim; a quote that is not in the cited passages
rejects it. The units enter as candidates, marked as not yet observed in execution.

## Graph storage

One typed property graph holds trajectories, experience units, and relations, each recorded
with how it was established (`observed`, `llm_judged`, `similarity`, `declared`):

- `derived_from` (unit → source trajectory), `implemented_by` (lesson → procedure)
- `fixed_by` (failure → observed correction), `contradicts`, `similar_to`
- `part_of`, `specializes`, `variant_of`
- `requires`, `alternative_to`, `conflicts_with`, `followed_by`
- `merged_into`, `supersedes`

Retrieval combines lexical (FTS5) and vector search over index keys — task descriptions,
applicability conditions, observed error signatures, guidance — and expands along
`fixed_by`, `requires`, `implemented_by`, and `alternative_to`, so a matched failure can
bring its correction or alternatives. With `--relate` (`MaintenancePolicy(judge_relations=True)`),
maintenance also asks the LLM how newly admitted units relate to existing ones. The default
backend is a single SQLite file; `GraphStore` is a protocol for other backends.

## LLMs and embeddings

Formation works offline with heuristics (precedents, error→fix lessons, step lists). An LLM
adds reflective, contrastive, and generalizing lessons, parameterized procedures, LLM-backed
adaptation, and refinement of units that fail in use.

```python
from agentexp.llm.anthropic import AnthropicLLM            # pip install "agentexp[anthropic]"
from agentexp.llm.openai_compat import OpenAICompatLLM, OpenAICompatEmbedder

lib = ExperienceLibrary.open(
    "exp.db",
    llm=AnthropicLLM(),                                     # claude-opus-5-5 by default
    embedder=OpenAICompatEmbedder("text-embedding-3-small"),
)
```

`create_llm` / `create_embedder` (and built-in clients `GLMCodingPlanLLM`, `DeepSeekLLM`,
`AnthropicLLM`, `OpenAICompatLLM`, `AliyunEmbedder`, `ZhipuEmbedder`, and
`OpenAICompatEmbedder`) support GLM Coding Plan, DeepSeek, Anthropic, Aliyun, Zhipu, and
any OpenAI-compatible endpoint (vLLM, Ollama, hosted gateways). A library opened in Python
has no embedder unless given one: retrieval is BM25 over index keys, offline and
deterministic. Chinese text is segmented into words (with `jieba` when installed, otherwise
character bigrams). Pass a real embedding model for paraphrase matching. A library remembers
its embedder; switch with `reindex=True`. The CLI and the web UI default to `auto`: a library
keeps the embedder it was indexed with, and a new one uses Aliyun's Qwen embedding model
(`aliyun`) when `DASHSCOPE_API_KEY` is set, else BM25.

## Integrations

**MCP.** `agentexp mcp --db exp.db` serves `exp_consult`, `exp_feedback`,
`exp_record_trajectory`, `exp_propose`, `exp_show`, and (when `--llm` is set) `exp_revise`
to any MCP client. `exp_consult` takes `project` (name or id), `facts`, `task_family`, and
`episode_id`, and `exp_record_trajectory` links consultations by `episode_id`; pass
`--judge` and `--min-relevance` to enable judged selection and relevance filtering:

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

See [`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md).

**Agent Skills.** `lib.import_skills("skills/")` imports `SKILL.md` folders as authored
procedural experience ([`examples/02_import_skills.py`](examples/02_import_skills.py)).

**Transcripts.** `Trajectory.from_openai_messages(...)` and
`Trajectory.from_anthropic_messages(...)` turn tool-calling transcripts into trajectories.

**Packs.** `lib.export_pack("pack.jsonl")` / `lib.import_pack(...)` share experience between
libraries; imported units re-enter as candidates. By default maintenance defers a pack's units
until a paired or collection check supports them; trust a pack you know with
`MaintenancePolicy(trust_packs=True)` (on the command line, `agentexp maintain --trust-packs`).
For example, [`docs/packs/agentExp-paper.jsonl`](docs/packs/agentExp-paper.jsonl) holds 231
units (in Chinese) that a model learned from reading the survey, deduplicated:

```python
from agentexp import Context, ExperienceLibrary
from agentexp.maintenance import MaintenancePolicy

lib = ExperienceLibrary.open("exp.db", policy=MaintenancePolicy(trust_packs=True))
lib.import_pack("docs/packs/agentExp-paper.jsonl")   # {'unit': 231, 'trajectory': 2, ...}
lib.maintain()                                       # admits the 231 units
guidance = lib.utilize("判断一条信息是否值得作为经验存入库中", [], Context())
print(guidance.render() if guidance else "no matching experience")
```

## Web UI

```bash
pip install "agentexp[ui]"
ZHIPUAI_API_KEY=... agentexp ui --db demo.db        # http://127.0.0.1:8765 (default: glm)
agentexp ui --llm deepseek --judge                 # or another provider / judged selection
agentexp ui        # later: reopens the library and model last used
```

![AgentExp web UI: one task answered without and with experience, side by side](docs/images/web-ui.png)

A local page shows a real model's answers to the same task without and with experience, side by
side, and lets you judge them and learn from the run. When web search is enabled in Settings
(`agentexp.search` / `TavilySearch` with `TAVILY_API_KEY`), a third column answers with
experience and cited web search results (`[n]`); search results are judged like the other
answers but never become experience. Sessions are kept in the library and grouped by project,
as in a desktop chat client. Other pages show the experience learned, every unit with its
history, and experience quality (the model's review, structural diagnostics, and the §7.2
audit). You can also learn from an article or paper (pasted, uploaded, or fetched by URL), from
stored trajectories, or from Agent Skills. The remaining pages are a retrieval debugger, batch
evaluation, and settings for the model, embedder, web search, API keys (saved to `.env`
beside `settings.yaml`), and library file. The interface is available in Chinese and English.
See [`src/agentexp/web/README.md`](src/agentexp/web/README.md).

## Command line

```bash
agentexp ingest run.json --format openai --outcome success   # form candidates
agentexp read paper.pdf --llm deepseek --focus "a coding agent" --project billing-api
agentexp projects --add billing-api --description "the billing service"
agentexp maintain --dry-run                                   # see what maintenance would do
agentexp maintain --relate --llm deepseek                     # also judge relations for new units
agentexp mcp --db exp.db --llm deepseek --judge --min-relevance 0.2
agentexp ui --judge
agentexp search "ModuleNotFoundError: No module named 'yaml'"
agentexp assess --queries held_out.jsonl                     # long, case-bound, unreachable units
agentexp assess --review missing --llm deepseek              # the model's review of each unit
agentexp show exp_1234abcd
agentexp list --status admitted
agentexp import-skills ./skills
agentexp export pack.jsonl && agentexp import-pack pack.jsonl --project billing-api
agentexp import-pack docs/packs/agentExp-paper.jsonl && agentexp maintain --trust-packs
agentexp stats
```

`--llm` takes `glm[:model]` (GLM-5.4 by default), `deepseek[:model]`, `anthropic[:model]`, or
`openai:<model>@<base_url>`; without it, formation is heuristic. `--embedder` takes `auto` (the
default: the library's own embedder; for a new library, `aliyun` when `DASHSCOPE_API_KEY` is
set, else `bm25`), `bm25` (no vectors), `aliyun[:model]`, `zhipu[:model]`, `openai:<model>`,
or `st:<sentence-transformers model>`.

## Roadmap

- 0.2: adapters for the Claude Agent SDK, OpenAI Agents SDK, and LangGraph; export of
  procedures as Agent Skills; Neo4j and Kuzu backends.

The evaluation protocols for the survey's three improvement claims — fixed experience reuse,
feedback-driven sustained improvement, and improvement of the learning mechanism (with
versioned, provenance-tracked mechanisms in `agentexp.mechanism`) — are in
`agentexp.evaluation` ([`examples/05_downstream_eval.py`](examples/05_downstream_eval.py);
design in [docs/design.md](docs/design.md) section 12).

## Development

```bash
uv sync --extra all
uv run pytest
uv run ruff check
```

The design and its invariants are in [docs/design.md](docs/design.md); each package under
`src/agentexp/` has a README with its part of it.

## Citation

If you use AgentExp, please cite the survey using the BibTeX entry below.

```bibtex
@misc{yan2026trajectories,
  title        = {From Trajectories to Experience: A Survey of Experience-Driven {LLM} Agents},
  author       = {Yan, Xiaohui and Zhang, Yingchen and Liu, Shiyao and
                  Huang, Xiaofei and Yue, Yuxin and Xia, Zaiyu and Yao, Jiayu and
                  Chen, Xinjie and Hu, Yun and Li, Furong and Liu, Shenghua and
                  Fan, Yixing and Li, Zixuan and Zhang, Ruqing and Guo, Jiafeng},
  year         = {2026},
  howpublished = {Preprints.org},
  url          = {https://www.preprints.org/manuscript/202610.0937},
  note         = {Preprint}
}
```

## License

Apache-2.0
