# Changelog

## Unreleased (0.1.0)

- Web UI: API keys entered on the Settings page are saved to the `.env` file beside
  `settings.yaml`, and `agentexp ui` reads the API keys in it at start-up.
- `settings.yaml` holds one machine's setup and is no longer tracked in the repository.
- Each package under `src/agentexp/` has a README describing its part of the design.
- `docs/packs/agentExp-paper.jsonl` now holds 231 deduplicated units from the survey (was 40),
  including passages the earlier readings left out.
- The CLI and the web UI default to the `auto` embedder: a library keeps the embedder it was
  indexed with, and a new one uses Aliyun's Qwen embedding model when `DASHSCOPE_API_KEY` is
  set, else BM25. A library opened in Python still has no embedder unless given one.

### Experience utilization

- The `strategy_synthesis` adapter and its Python types have been retired. In Python, use
  `DirectUse()` and read `SituatedGuidance.items` or call `render()`. Existing UI settings
  migrate to `direct`. Explicit requests for the retired adapter are rejected. MCP
  `exp_consult` retains `strategy: null` for older clients, and saved session traces
  still show previously generated strategies.

- A unit whose requirement is excluded or does not fit the budget is no longer supplied.
- Decision reasoning is delivered for the first `reasoning_units` supplied units in rank
  order (`Selector(reasoning_units=1)` by default; `None` for all); the rest are delivered
  condensed, with directive and analysis. A unit that does not fit the budget in full is
  condensed before it is skipped. Condensed text is recorded on the usage event
  (`supplied_text`) and marked on `GuidanceItem.condensed`.
- Procedures are delivered with preconditions, parameters, and completion criterion; the
  heuristic former no longer records the source task's output as a completion criterion.
- Observed gain ranks per executor when there is enough data.
- New: `LoopTrigger` (in the default trigger), `min_relevance`, one further search when
  every candidate is excluded, `alternative_to` expansion, delivery-time removal of
  identically worded units, repeat marks within an episode, `Episode.revise` with a budget
  and usage records, and model-judged relations (`agentexp maintain --relate`).
- MCP: `exp_consult` takes `facts`, `task_family`, and `episode_id`; `exp_record_trajectory`
  links an episode's consultations; `exp_revise`; `agentexp mcp --judge --min-relevance`.
- Web UI and `agentexp ui --judge`: optional model-judged selection.
- `ProceduralReconfiguration` no longer asks for inserted steps, which its rules forbid.
- Lifecycle code changed, so libraries register a new mechanism id.


- Projects: `Project` records (`create_project`, `projects`, `delete_project`), trajectories
  and units scoped to a project, and `Context.project`, which ranks the project's units first,
  then general units, then other projects' (`scope_weights`); scope never excludes.
  `set_project()` rescopes a unit as a versioned update. `agentexp projects`, `--project` on
  `read` and `import-pack`, and a `project` argument on the MCP `exp_consult` and
  `exp_record_trajectory`.
- Learning from documents: `learn_from_document()` / `agentexp read` reads an article or paper
  (text, Markdown, PDF, HTML, or a URL) as a reading trajectory and forms candidates that cite
  passages and quote them verbatim, optionally reviewed by the model.
- Web UI (`agentexp ui`): answers with and without experience side by side, verdicts and
  learning from a run, sessions grouped by project, the experience overview and all units,
  experience quality, learning from documents, trajectories, and Agent Skills, a retrieval
  debugger, batch evaluation, and settings. Chinese and English.
- Web search (`agentexp.search`, design.md section 14): a `WebSearch` protocol and
  `TavilySearch` (`TAVILY_API_KEY`), metered as `search_calls` / `search_seconds` in `Cost`.
  The web UI's comparison adds a third answer, with experience and web search results, cited
  as [n]; it is turned on in Settings (`search` in `settings.yaml`). Search results never
  become experience, and the third answer is judged but not learned from.
- GLM, DeepSeek, and Aliyun providers; the web UI uses `glm` (GLM-5.4) by default.
- Removed: allocation of shared experience among several agents (survey section 5.2.3):
  `Context.role`, `role:<name>` conditions, `AllocationPolicy`, per-recipient blocking
  (`block_per_recipient`), and `compare_placement`. Usage events stored with a role still load.

Lessons carried over from running an experience graph inside a multi-agent research system:

- `ExperienceUnit.title`: a short label of what each unit is about, written by LLM formers (or
  passed to `exp_propose`) and otherwise derived from the guidance; shown by the CLI listings
  and the web UI, never supplied to agents.
- Experience is formed, and reviewed, in Chinese by default; `ExperienceLibrary(language="en")` restores
  English.
- `Judge`: optional judged selection. One model call keeps the pooled units whose conditions
  hold for the request (possibly none), keeps the set free of contradictions, and restates
  each for the request; a failed call supplies nothing.
- Rewrites by the judge and the LLM adapters may only remove, bind to entities the request
  names, and reorder; over-long rewrites are discarded rather than cut.
- `ExperienceUnit.reminder` and `SituatedGuidance.render_reminders()` restate habits at the
  end of each request; the MCP `exp_consult` result carries them.
- Retrieval lets the query's focus (subgoal, symptoms) decide and weighs the task every
  consultation shares at `context_weight`.
- Usage events record the version of each supplied unit and the adapted text the agent read.
- `utility_gain()`: success with a unit applied versus without it, within task families, with a
  standard error. Retirement uses its upper bound (`max_retire_gain`, `min_baseline`) instead of
  the raw success rate, which now only flags a unit for review (`nominate_below`, replacing
  `min_utility`); with a runner, a paired check confirms a retirement first. Usage statistics
  count each episode once, however often it consulted.
- Paired and collection checks supply the unit through the library's selection and adapter,
  take `CheckTask(task, context)`, skip tasks where the unit would not be supplied, repeat each
  arm `check_repeats` times, and defer a candidate when the result is inconclusive
  (`confidence_z`) or no task applies.
- Retirement tiers (survey section 6.4). Downweighting: sweeps cache each unit's observed
  gain and selection ranks by it once it rests on enough episodes (neutral before), with
  exploration turns (`explore_every`, `UsageEvent.explored`) that ignore it. Archiving:
  `protect_coverage` keeps a unit that an admitted unit requires, or that is the only one keyed
  to an error symptom, from retiring for lack of gain; `restore()` brings an archived unit back
  through admission. Deletion: `purge()` erases a retired or rejected unit and leaves a
  tombstone, refused while anything active relies on it.
- Region-level consolidation (survey section 6.2.2): sweeps nominate regions of related
  units; `consolidate_region()` (or `consolidate_regions=True` with a model and runner)
  replaces one jointly, kept only if every original condition has a fate checked against the
  new units, every original's evidence is carried, every recorded request is still covered,
  and, with a runner, it does no worse than the region; `rollback_region()` undoes it whole.
- Learning mechanism versions (survey sections 2.5 and 7.5): the library's configuration
  and lifecycle source are hashed into a mechanism id (`agentexp.mechanism`), registered in
  the store with its parent and `Provenance` (who produced it, from which trajectories, how it
  was selected), and stamped on formed units, history records, usage events, and evaluation
  states. `revise_mechanism()` switches to a revision; `fork(provenance=...)` records one on a
  copy. `LearningConfig` no longer takes `mechanism`/`produced_by`: the audit reads them from
  the registry, and `mechanism_contrast` reports the changed parts of the spec, the producer,
  and whether each configuration's mechanism formed the units along the stream, and refuses
  two configurations running the same mechanism.
- `ExperienceUnit.producers`: the executor models whose trajectories a unit was formed from,
  recorded at formation and merged on absorption (provenance).
- Evaluation protocols for survey sections 7.3-7.5: `compare_access` (fixed experience reuse),
  `stream_comparison` and `checkpoint_audit` (sustained improvement), `mechanism_contrast`
  (improvement of the learning mechanism), `utilization_report` and the four-condition
  `replay`. `ExperienceLibrary.fork()` and `SQLiteGraphStore.clone()` give each condition its
  own copy. Example: `examples/05_downstream_eval.py`.
- Cost accounting: `Cost` (LLM calls and tokens, embeddings, agent runs, time) on each
  consultation's usage event, on `FormationResult` and `MaintenancePlan`, and totalled by
  `ExperienceLibrary.costs()` and `agentexp stats`. Providers report tokens through
  `last_usage`; calls without it are counted as unmetered.
- Refinement keeps a revision only if it still passes the support check and, with a runner,
  does no worse than the original on the failed task and the paired tasks; the counterexample
  cites a step span that exists. Revisions and rollbacks redraw `similar_to` edges, and
  consolidation re-measures similarity before merging.
- `invalidate(trajectory_id)` and `relabel(trajectory_id, outcome)` carry a source correction to
  the units built on it; `ExperienceUnit.lineage` records absorbed and merged units.
- Pack units record `source` and, unless `trust_packs`, need a paired or collection check to be
  admitted: a pack's claim of human authorship no longer skips checks.
- `Feedback.step_span` for step-level feedback; `Trajectory.attempt_group` (and
  `episode(attempt_group=...)`) ties retries together. Contrastive formation no longer pairs
  trajectories that share neither a goal nor a task family.
- Closed-loop episodes admit what they formed and sweep the repository every `sweep_every`
  episodes; `maintain(sweep=False)` skips deferred candidates, consolidation, and retirement.
- Admission with `judge_support=True` defers a candidate when the support judge gives no
  verdict or the provider fails, instead of admitting it unjudged.
- `assess()` / `agentexp assess`: one entry for experience quality, reported side by side with
  no composite score: structural diagnostics (long, case-bound, and unreachable units, with
  `--queries`), the model's review (1-5 scores and feedback per unit, stored as `Review`
  records keyed by a content hash, never written onto units), and the survey §7.2 audit against
  a declared `QualityReference`. Replaces `audit()` / `agentexp audit`. Assessing changes no
  unit.
- The rendered block states that the agent's instructions and the task's requirements take
  precedence over experience.

- Experience unit `E = <g, c, e, r>` with precedent, lesson, and procedure carriers;
  trajectories; typed relations that record how they were established; usage events that
  count retrieved, selected, supplied, and applied units separately.
- Embedded SQLite graph store with versioned history, FTS5 and vector search over index keys,
  and savepoint transactions.
- Formation: precedent, corrective (`fixed_by`), procedure (optional replay verification),
  and LLM-backed reflective, contrastive, and generalizing formers; grounding checks.
- Utilization: triggers, hybrid retrieval with relation expansion, applicability filtering,
  set construction under a delivery budget, and direct or LLM-backed adaptation.
- Maintenance: admission with duplicate absorption, consolidation, LLM refinement of units
  that fail in use, retirement, support / paired / collection-level checks, dry-run plans,
  and rollback.
- `ExperienceLibrary` facade, `Episode` helper, Agent Skills and JSONL pack import/export,
  OpenAI and Anthropic transcript converters, Anthropic and OpenAI-compatible providers.
- MCP server and `agentexp` command line.
