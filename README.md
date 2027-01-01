# AgentExp

**English** | [简体中文](README.zh-CN.md)

**An open-source Agent Experience Engine — so Claude Code, coding agents, and your own LLM agents stop repeating the same mistakes.**

> **Memory remembers *what happened*. Skills encode *static procedures*. AgentExp learns *what worked*** — grounded in real trajectories, checked against applicability conditions, versioned, and auditable in a single SQLite file.

An agent that solves a bug or navigates a tricky repo once often repeats the exact same detour in the next session. **AgentExp** captures what actually worked (and what failed) as structured **experience**, verifies whether it applies to the current task, supplies it at the right moment, and continuously deduplicates, refines, merges, or retires it as your codebase and workflows evolve.

![AgentExp Web Workbench: one task answered without and with experience, side by side](docs/images/web-ui.png)

> Status: pre-release (`0.1.0.dev0`). Built on the lifecycle from [*From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*](https://www.preprints.org/manuscript/202610.0937) ([paper list](https://github.com/xiaohuiyan/awesome-experience-driven-agents)).

---

## Why an Experience Engine?

| | Agent Memory / RAG | Agent Skills (`SKILL.md`) | **AgentExp (Experience Engine)** |
|---|---|---|---|
| **What it stores** | Raw facts, chat history, embeddings | Hand-written static procedures | Actionable lessons, procedures & precedents grounded in evidence |
| **When it triggers** | Top-k similarity | Manual or prompt-level match | Intent + applicability condition checks before injection |
| **How it evolves** | Grows unbounded, drifts over time | Manually edited by humans | Versioned maintenance: admit, dedupe, resolve conflicts, refine, merge, retire, rollback |
| **Proof it helps** | Hard to tell if a memory helped | No utility tracking | Tracks real usage & downstream outcome utility separately from reliability |
| **Portability** | Locked to a store/schema | Markdown folders | Single SQLite file + shareable `.jsonl` **Experience Packs** |

---

## Quick Start

Pick the workflow that matches how you use agents:

### 1. Claude Code & Coding Agents (Zero-Friction Hooks or MCP)

```bash
pip install "agentexp[mcp]"
```

**Option A — Lifecycle Hooks (recommended, zero prompting needed):**  
Wire AgentExp directly into Claude Code's `UserPromptSubmit`, `PreToolUse`, `PostToolUse`, `PostToolUseFailure`, and `Stop` hooks. It automatically consults experience at task start, before destructive `Bash` commands, and after tool errors; captures ground-truth `pytest` / `cargo test` / `npm test` verdicts; learns in a detached background process on `Stop`; and scopes experience per repository (`cwd`).

```bash
# Claude Code (~/.claude/settings.json)
agentexp hooks-config --db ~/.agentexp/exp.db --llm anthropic

# Antigravity (~/.gemini/config/hooks.json)
agentexp agy-hooks-config --db ~/.agentexp/exp.db --llm openai:gpt-4o-mini
```

Merge the printed `"hooks"` block into `~/.claude/settings.json` (for Claude Code) or `"agentexp"` into `~/.gemini/config/hooks.json` (for Antigravity).

**Option B — MCP Server (Claude Code, Claude Desktop, or any MCP client):**

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

Exposes `exp_consult`, `exp_feedback`, `exp_record_trajectory`, `exp_propose`, and `exp_show` over stdio. See [`examples/03_mcp_claude_code.md`](examples/03_mcp_claude_code.md) for full setup, LLM options, and project scoping.

---

### 2. Custom Agents (Python SDK)

```bash
pip install agentexp
```

Works offline with zero API keys (heuristics + BM25), or with any LLM/embedder for semantic formation and retrieval:

```python
from agentexp import Context, ExperienceLibrary, Feedback, Step, Trajectory

with ExperienceLibrary.open("exp.db") as engine:
    # 1. Form candidate experience from a completed trajectory
    engine.form(trajectory)

    # 2. Maintain: admit, dedupe, resolve conflicts, retire stale units (versioned)
    engine.maintain()

    # 3. Utilize: check applicability conditions before supplying guidance
    guidance = engine.utilize(
        task="Make the failing tests of the inventory service pass",
        history=[Step(action="run: pytest", observation="ModuleNotFoundError: No module named 'yaml'")],
        context=Context(permissions=["read_env"], executor="claude-sonnet"),
    )

    # 4. Close the loop: record outcome & which units were actually followed
    engine.record_outcome(guidance.usage_id, outcome="success", applied=guidance.unit_ids()[:1])
```

Run the complete offline example: `uv run python examples/01_quickstart.py` (see also [`examples/06_react_harness_closed_loop.py`](examples/06_react_harness_closed_loop.py)).

---

### 3. Visual Workbench (Inspect, Compare, Maintain & Debug)

Want to see what your agent learned, debug why an experience did or didn't fire, compare answers with vs. without experience side by side, or distill experience from docs and `SKILL.md`?

```bash
pip install "agentexp[ui]"          # or from source: uv sync --extra all

export ANTHROPIC_API_KEY=...        # or OPENAI_API_KEY / DEEPSEEK_API_KEY / ZHIPUAI_API_KEY
agentexp ui --db demo.db            # → http://127.0.0.1:8765
```

Click **Load examples** on an empty database to try the built-in test-repair example immediately. API keys and models can also be configured on the **Settings** page (saved locally to `settings.yaml` and `.env`, never sent to the browser). Supports English and Chinese, light/dark themes, with no frontend build step or CDN.

---

## The Experience Loop

```
   task / trajectory ──▶ form ──▶ candidates ──▶ admit ──▶ utilize (checked) ──▶ outcome
                                      ▲                                             │
     docs · papers · SKILL.md ────────┘           dedupe · conflict · refine · merge · retire
```

1. **Acquire** — Distill actionable experience from agent trajectories (Hooks, MCP, SDK), technical docs/papers (`.txt`, `.md`, `.pdf`, `.html`, arXiv URLs — with quote-grounded verification), or existing Agent Skills (`SKILL.md` folders, zips, GitHub URLs).
2. **Utilize** — Retrieve via BM25 or embeddings, expand via typed graph relations (`fixed_by`, `requires`, `contradicts`, `supersedes`), check applicability conditions against the current context, and inject only what fits.
3. **Maintain** — Deduplicate, detect conflicts, refine from failed uses or human feedback, merge, distill clusters into general rules, and retire unreliable units with coverage protection. **Every maintenance action is previewed, versioned, and reversible.**
4. **Evaluate & Share** — Debug retrieval without mutating state, run paired A/B batch evaluations on a copy of the database, and share experience across teams or repos via **Experience Packs**:

```bash
agentexp export team-pack.jsonl --db ~/.agentexp/exp.db
agentexp import-pack team-pack.jsonl --db ~/.agentexp/exp.db
```

[`docs/packs/agentExp-paper.jsonl`](docs/packs/agentExp-paper.jsonl) is an example pack containing 231 experience units distilled from reading the survey paper.

---

## What an Experience Unit Is

AgentExp models each unit (v11) as `E = <intent, guidance, conditions, evidence, reliability>`:

- **Intent**: the subject, operation, and decision variable ([intent-first search](docs/intent-first.md) is opt-in).
- **Guidance**: what to do, avoid, or check — as a *lesson*, a *procedure* (steps or code), or a *precedent* (trajectory segment).
- **Conditions**: when it applies, checked against the current request/context before injection.
- **Evidence**: exact trajectory steps or document passages it was derived from.
- **Reliability & Utility**: evidential strength (`reliability`) and real-world payoff (`utility`) are tracked separately.

All units, trajectories, reviews, version history, and typed relations live in **a single SQLite file**.

---

## Web Workbench Pages

| Group | Pages |
|---|---|
| **Sessions** | Side-by-side comparison (baseline vs. experience-assisted) with full retrieval trace, condition checks, blind comparison, staged decision search, and human/model judging & learning. Grouped by **Projects**. |
| **Experience** | **Experience overview** (cards grouped by task family), **All units** (filter, batch admit, evidence/version/relation drawer), **Quality assessment** (health score, weak criteria, one-click refine/retire). |
| **Acquisition** | **Learn from materials** (paste/upload/URL/arXiv with quote verification), **Distill from trajectories**, **Distill from skills** (`SKILL.md` import or distillation). |
| **Maintenance** | **Deduplication**, **Conflict detection**, **Refinement**, **Merge**, **Retirement**, **Distillation** — all previewed, versioned, and rollback-safe. |
| **Debugging** | **Retrieval** (dry-run score & selection trace), **Batch evaluation** (paired with/without experience benchmark on a DB copy with success rate, transitions, and cost). |

### Safety guarantees

- Comparing, browsing, retrieval debugging, and quality assessment **never mutate** a unit.
- Learning happens only when triggered; new units enter as **candidates** until admitted.
- Maintenance is **versioned and reversible**; retirement is soft.
- Batch evaluation runs on a **copy** of the database; every LLM/search call is metered.
- The UI has no authentication and binds to `127.0.0.1` by default — keep it local.

---

## Models, Embeddings & CLI

| Provider | `--llm` | Environment Variable |
|---|---|---|
| Anthropic | `anthropic[:model]` | `ANTHROPIC_API_KEY` |
| OpenAI / vLLM / Ollama / compatible gateways | `openai:<model>@<base_url>` | `OPENAI_API_KEY` |
| DeepSeek | `deepseek[:model]` | `DEEPSEEK_API_KEY` |
| Zhipu GLM Coding Plan (default in UI: GLM-5.4) | `glm[:model]` | `ZHIPUAI_API_KEY` |
| Tavily web search *(optional, for UI Sessions compare)* | (Settings page) | `TAVILY_API_KEY` |

By default, retrieval uses offline **BM25** (with Chinese word segmentation). For semantic retrieval, configure `--embedder` (`openai:<model>`, `zhipu`, `st:<sentence-transformers model>`, or set `DASHSCOPE_API_KEY` for Qwen embeddings).

<details>
<summary>Optional: Bailian System One decision model for Web UI selection</summary>

Set the following in `.env` beside `settings.yaml` with your `DASHSCOPE_API_KEY` and restart `agentexp ui` (see [Bailian workspace](https://help.aliyun.com/zh/model-studio/obtain-the-app-id-and-workspace-id) and [System One API](https://help.aliyun.com/zh/model-studio/decision-model-api)):

```dotenv
AGENTEXP_DECISION_MODEL=decision-model
DASHSCOPE_WORKSPACE_ID=your-workspace-id
DASHSCOPE_REGION=cn-beijing
AGENTEXP_DECISION_MIN_CONFIDENCE=0.5
```

With judged selection enabled, System One filters up to 16 candidates per call (default confidence threshold `0.5`). Clear `AGENTEXP_DECISION_MODEL` and restart to restore the default judge. Intent-first selection bypasses this judge.

</details>

**CLI commands** (`agentexp --help`):

```bash
agentexp hooks-config | mcp | ui | ingest | read | maintain | assess | search | list | show | export | import-pack | stats
```

**Core package only:** `pip install agentexp` installs the engine and CLI with zero web UI dependencies (`import agentexp` never loads `agentexp.web`).

For architecture, data model, and invariants, see [docs/design.md](docs/design.md) and [`src/agentexp/web/README.md`](src/agentexp/web/README.md).

---

## Development

```bash
uv sync --extra all
uv run pytest          # offline, no API keys needed
uv run ruff check
uv run agentexp ui
```

## Research & Citation

AgentExp is the reference engine behind our survey [*From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*](https://www.preprints.org/manuscript/202610.0937) ([curated paper list](https://github.com/xiaohuiyan/awesome-experience-driven-agents)). If you use AgentExp in research, please cite:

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
