# AgentExp Web UI

A local web interface for watching the experience lifecycle work: formation, storage, indexing,
retrieval, and utilization. Its main page puts one task side by side, answered by a real model
**without** experience (left) and **with** situated guidance from the library (right). You can
then judge both answers and let the library learn from the run.

The backend is FastAPI. The frontend is a static single page shipped inside the package (no Node
build, no CDN), so it works offline apart from the model calls. The interface is available in
Chinese and English.

## Run it

```bash
pip install "agentexp[ui]"            # fastapi + uvicorn; or: uv sync --extra all

export DEEPSEEK_API_KEY=...
agentexp ui --db demo.db --llm deepseek
# AgentExp UI on http://127.0.0.1:8765  (library demo.db, model deepseek)
```

| Option | Default | Meaning |
|---|---|---|
| `--db` | `agentexp.db` | SQLite library file; created if missing |
| `--llm` | — (required) | `provider[:model][@base_url]` |
| `--embedder` | `hash` | `hash`, `openai[:model]`, `aliyun`, `zhipu`, `st[:model]` |
| `--host` | `127.0.0.1` | interface to bind |
| `--port` | `8765` | port |

The comparison needs a real model, so `--llm` is required. API keys are read from the
environment on the server and never reach the browser:

| `--llm` | Key |
|---|---|
| `deepseek` | `DEEPSEEK_API_KEY` |
| `anthropic` | `ANTHROPIC_API_KEY` |
| `glm` | `ZHIPUAI_API_KEY` |
| `openai:<model>@<base_url>` | `OPENAI_API_KEY` (any OpenAI-compatible endpoint) |

The default `hash` embedder is offline and deterministic. Use a real embedding model if you
want paraphrases to match.

If the library is empty, a banner offers to **load examples**. This adds the survey's running
example (a missing-dependency test failure, its failed attempt, and a release task) and admits
the units formed from it. No model is needed for this step.

## Pages

1. **With vs. without**: the main page.
   - Enter a task. You can also give the executor, role, task family, permissions, and a
     reference answer.
   - Both answers are shown with their time and cost.
   - The right column shows the injected experience:
     - the funnel *retrieved → selected → supplied*;
     - each supplied unit with its conditions and reliability;
     - the exact text placed in the prompt;
     - why each other candidate was excluded.
   - Mark each side ✓/✗ with feedback, or **auto-judge** with the model against the reference
     answer.
   - **Learn from this run** stores both runs as trajectories, forms candidates, and runs
     admission on them.
2. **Distilled experience**: the library as cards, grouped by task family.
   - Lessons, procedures (preconditions, steps, completion criterion, code), and precedents.
   - Applicability conditions, with the essential ones highlighted.
   - Reliability, supplied/applied counts, and utility gain.
   - The source trajectories and the cited steps each unit was distilled from.
3. **Library**: a filterable table of every unit, in any status.
   - The detail drawer shows guidance, evidence linked to trajectory steps, version history
     with the mechanism id, relations, index keys, usage, and gain.
4. **Formation & maintenance**:
   - Paste a trajectory (AgentExp JSON, OpenAI messages, or Anthropic messages) to see the
     candidates and check results.
   - **Preview** a maintenance plan (admit, consolidate, region proposals, retire) with
     reasons, then **apply** it.
5. **Retrieval**: a retrieval debugger. For a query and context it shows:
   - every candidate with its score and where it came from (a direct match, or reached through a
     typed relation);
   - the outcome of selection for each candidate and the reason;
   - the final text the agent would receive.
6. **Batch evaluation**: one task per line, optionally `task || reference`.
   - Runs `compare_access` and reports success rates, the paired difference with its standard
     error, the four transition counts, and cost.

The header shows the provider and model, the embedder, the mechanism id, the number of
admitted units, and the language switch. The language follows the browser until you switch it.

## What changes the library

The UI follows the library's invariants (see [`docs/design.md`](../../../docs/design.md)):

- **Comparing, searching, and browsing never write units.**
  - A comparison records one usage event for the right-hand side.
  - Judging it reports the outcome. Every supplied unit counts as applied, because the
    single-turn agent sees all of them.
  - The retrieval page and the experience page record nothing.
- **Learning happens only when you ask.** This means *Learn from this run*, *Run formation*,
  *Apply* maintenance, or *Load examples*. New units enter as candidates and only maintenance
  admits them.
  - A run can be learned once, and only after it has been judged.
  - The two sides share an attempt group, so a success/failure pair can form contrastive
    lessons.
- **Batch evaluation runs on `ExperienceLibrary.fork()`.** The library you are viewing is
  unchanged afterwards.
- **All model calls are metered**, so their cost shows up in `agentexp stats` and in the
  library's cost report.

## Security

The UI has no authentication. Anyone who can reach it can read the library and spend your API
credits. It binds to `127.0.0.1` by default, and `agentexp ui` warns when `--host` is anything
else. Model output and unit text are always inserted as text, never as HTML.

## HTTP API

The page uses only these JSON endpoints. Interactive docs are at `/api/docs`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/status` | provider, model, embedder, mechanism id, counts, cost |
| POST | `/api/seed` | load the example trajectories and admit what forms |
| POST | `/api/compare` | answer a task without and with experience |
| POST | `/api/judge` | record a manual or model verdict for each side |
| POST | `/api/learn` | form and admit candidates from a judged comparison |
| POST | `/api/trajectories` | form candidates from pasted JSON (`trajectory`, `openai`, `anthropic`) |
| GET | `/api/trajectories/{id}` | one stored trajectory |
| POST | `/api/maintain` | maintenance plan (`dry_run`) or apply it (`sweep` for the whole library) |
| GET | `/api/units` | unit list (`status`, `form`, `family`, `q`) |
| GET | `/api/units/{id}` | unit detail: history, relations, keys, usage, evidence |
| GET | `/api/experience` | distilled experience cards and overview (`status`, `form`, `family`, `q`, `sort`) |
| POST | `/api/search` | retrieval and selection trace without recording usage |
| POST | `/api/eval` | batch with/without comparison on a fork |

You can embed the app in your own process:

```python
from agentexp import ExperienceLibrary
from agentexp.llm.deepseek import DeepSeekLLM
from agentexp.web import create_app

llm = DeepSeekLLM()
app = create_app(ExperienceLibrary.open("demo.db", llm=llm), llm, provider="deepseek")
# uvicorn.run(app, host="127.0.0.1", port=8765)
```

## Layout

```
web/
  app.py      FastAPI app and endpoints (one lock serializes library access)
  agent.py    single-turn answer agent, LLM judge, run → Trajectory
  seed.py     example trajectories for an empty library
  static/     index.html, app.js, i18n.js (zh/en strings), style.css
```

Tests are in `tests/test_web.py`. They use `ScriptedLLM` and an in-memory library, so they run
offline: `uv run pytest tests/test_web.py`.
