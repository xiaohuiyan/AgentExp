# AgentExp design

AgentExp is an experience library for LLM agents. It is the reference implementation of the
framework in *From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*, and
it is meant to be used directly: `pip install agentexp`, open a library file, and give an agent
access to experience formed from earlier task trajectories.

This document fixes the concepts, the data model, the module boundaries, and the invariants
that the code must keep. When code and this document disagree, fix one of them; do not let
them drift.

## 1. Concepts

**Agent experience** is action-guiding information grounded in one or more task trajectories
and retained to guide later episodes where it applies. Three requirements follow:
grounding in trajectories, retention beyond the source episode, and behavioral relevance.
Correctness and benefit are *not* requirements; they are properties that the library checks
and records.

An **experience unit** is described along five dimensions, `E_i = <o_i, g_i, c_i, e_i, r_i>`
(extending the survey's `<g, c, e, r>` by separating the unit's target objective `o` from its
applicability constraints `c`):

| Dimension | Field | Meaning |
|---|---|---|---|
| target goal `o` | `goal` | Functional objective or decision intent the unit serves, matched to its `granularity`. |
| guidance `g` | `guidance` | What the unit tells the agent to do, avoid, check, or consult. |
| applicability conditions `c` | `conditions` | Runtime trigger state, environment, tool, permission, and executor assumptions under which it applies (and exclusions). |
| execution evidence `e` | `evidence` | Pointers to the trajectory segments that support it, and to counterexamples. |
| reliability evaluation `r` | `reliability` | How strong that support is and how uncertain it remains. |

Each unit has one of three **representational forms**:

- **trajectory-level** — a *precedent*: a trajectory or segment kept for comparable situations;
- **semantic-level** — a *lesson*: guidance stated as a sentence that can be read without the source episode;
- **procedural-level** — a *procedure*: reusable steps, parameters, dependencies, or code.

Units may also be tagged by **type**, the outcome their guidance draws on: success, failure,
comparative, corrective. Form and type are independent.

**Reliability is not utility.** Reliability asks whether the guidance is well supported under its
stated conditions and is stored on the unit. Utility asks whether using it pays off for a given
executor and task; it depends on context and is stored separately, as usage statistics keyed by
`(unit, executor, task_family)`. Two estimates come from those statistics, one record per
episode however often it consulted: `utility()`, the success rate of episodes that applied the
unit, ranks candidates; `utility_gain()` compares those episodes with comparable baseline
episodes (stratified by `(task_family, error_triggered)`, and when `task_family` is unset only
against counterfactual episodes where the unit was at least retrieved/considered), and is what
retirement uses. A success rate alone cannot tell an unneeded unit from one whose tasks are
hard, and comparing error-triggered recoveries against smooth error-free runs would penalize
units used only after failures. Both are observational, since the agent chose what to apply; a
paired check is the stronger evidence.

Where guidance comes from is recorded as `origin`: `agent_formed`, `human_authored`, or
`imported`. Skills that people write from their own practice are experience grounded in human
trajectories; they enter the library through import and admission, never through formation,
and usually carry no recorded evidence.

Articles and papers are written-down experience too: what others did and found. Reading one is
an episode of its own, so a document enters as a **reading trajectory**, one step per passage
with the passage text as its observation (`tags=["document"]`, outcome `unknown`). Units
learned from it cite passage spans like any other evidence, so invariant 4 holds unchanged;
they are recorded as `origin="imported"`, `source="doc:<title>"`, and carry no outcome label,
because nothing read has yet been observed to work. Their use is then measured like any
other unit's, and the reading trajectory can be invalidated like any other source.

A unit learned from a document also records when that document was published, as
`source_time` (`YYYY`, `YYYY-MM` or `YYYY-MM-DD`, no more precise than the source states it):
a finding's age bears on whether it still holds. The time comes from whoever supplies the
document, else from the document's own metadata (an HTML page's citation, Dublin Core or
article date tags; an arXiv or ACL Anthology id in its URL or file name, which gives the month
or only the year), else from a date the passages
themselves state, which the reading model reports and which is kept only if its year is written
in the passages read. A PDF's file creation date is not a publication date and is not used.
With none of these, `source_time` stays unset; it is never guessed. Skills and units formed from
episodes here leave it unset (their time is `created_at`). Units learned before the field
existed are dated by `backfill_source_times` (`agentexp backfill-source-time`) from what their
reading trajectory records, without a model call; each change is a versioned `source_time`
update with history, so it can be rolled back. A person may date a whole collection by a
fragment of its source paths (`--venue ACL26=2026-01-05`, e.g. a conference's submission
deadline); that statement replaces whatever time its units hold.

## 2. Lifecycle

The library implements the four lifecycle functions of the survey as separate packages:

| Function | Package | Question | Output |
|---|---|---|---|
| Formation | `agentexp.formation` | What can be learned from a trajectory? | *candidate* units |
| Organization | `agentexp.organization` | How is experience stored so it can be found and interpreted? | index keys and typed relations |
| Utilization | `agentexp.utilization` | How should experience guide the current decision? | situated guidance `A_{k,t}` (possibly empty) |
| Maintenance | `agentexp.maintenance` | What should be admitted, kept, revised, or retired? | repository updates with history |

The closed loop of the survey maps onto the facade:

```
A_{k,t}   = Utilize(R_k, q_k, h_{k,<=t})     -> ExperienceLibrary.utilize(...)
(y_k,T_k) = Execute(q_k, R_k)                -> the agent (outside the library)
E_k       = Form(T_k, R_k, H_<k)             -> ExperienceLibrary.form(trajectory)
R_{k+1}   = Update(R_k, E_k, T_k)            -> ExperienceLibrary.maintain(candidates)
```

### Invariants

These follow from the survey's responsibility boundaries. Tests enforce them.

1. **Formation only proposes.** `form()` returns units with `status="candidate"`. Only
   maintenance moves a unit to `admitted`, `deferred`, `rejected`, or `retired`.
2. **Retrieval is not use.** Retrieval returns candidates; selection fixes the supplied set;
   the agent decides whether to apply it. Usage events count *retrieved*, *selected*, *supplied*,
   and *applied* separately, and only *applied* with an outcome feeds utility estimates. They
   also record the version of each supplied unit and the adapted text the agent actually read:
   a revised unit keeps its id, and an adapted one reads differently in every task.
3. **Adaptation is ephemeral.** `utilize()` returns `SituatedGuidance` for the current decision.
   It never writes a new unit. Turning an in-episode correction into a unit goes through
   `form()` and `maintain()` like any other candidate.
4. **Grounding is checked at formation.** Every evidence reference must point to a step span
   that exists in the cited trajectory. Content produced by rewriting is marked `derived=True`;
   it is not itself an observed result.
5. **Target goal and conditions are required.** A newly formed candidate without a target
   `goal` or without applicability `conditions` is rejected by the formation check; headless or
   over-generalized guidance is the most common formation error.
6. **Every update is versioned.** Maintenance writes an append-only history record with the
   operation, the check level that justified it, and the previous version, so any update can be
   rolled back. The one exception is an explicit `purge` of a retired or rejected unit
   (privacy, contamination), which erases its content and history and leaves a tombstone.
7. **Authored skills can be protected.** With `protect_authored=True`, maintenance may retire
   but never rewrite a `human_authored` unit.

## 3. Data model

All records are pydantic v2 models in `agentexp.model`.

### Trajectory

`T = (q, h, f)`: the task request, the interaction history, and the available outcomes and
feedback.

```
Trajectory
  id, task (q), steps: [Step(observation, action, thought?, error?)], output (y)
  feedback: [Feedback(source = env | verifier | self | model | human, value, text, step_span?)]
  outcome = success | failure | partial | unknown
  end = completed | terminated | budget_exhausted
  executor: {model, agent, tools}, environment: {...}, tags, task_family, project?,
  attempt_group, created_at
```

A self-assessed outcome label (`source="self"`) is kept apart from an independent one; formers
and maintenance can weigh them differently. Feedback with a `step_span` evaluates those steps
(whether an action ran, whether it changed what it was meant to) and does not label the
outcome; its span must exist. Attempts at the same goal share an `attempt_group`, so a retry
can be compared with the attempt it followed. A label found wrong later is corrected with
`relabel()` (section 8), not by editing the record.

### ExperienceUnit

```
ExperienceUnit
  id, form = trajectory | semantic | procedural
  title            what the unit is about, as a web page's title
  goal     (o)     functional objective or decision intent it serves, matched to granularity
  types ⊆ {success, failure, comparative, corrective}
  granularity = task | subtask | step
  guidance  (g): Precedent(trajectory_id, step_span, summary)
               | Lesson(text, analysis, decision_guide)
               | Procedure(name, steps, params, preconditions, termination, code?,
                           analysis, decision_guide)
  conditions (c): Conditions(when, items: [Condition(kind, statement, essential, key?,
                                                     excludes)])
                  kind = task | environment | tool | permission | executor
  evidence  (e): [EvidenceRef(trajectory_id, step_span, role = supports | contradicts, derived)]
  reliability (r): Reliability(alpha, beta, check_level, label_source, notes)
                   check_level = none | support | paired | collection
  reminder?        one line restated at the end of each request while the unit is in use
  status = candidate | deferred | admitted | rejected | retired
  origin = agent_formed | human_authored | imported
  source?          where it entered when not formed from an episode here:
                   skills:<dir> | pack:<file> | doc:<title> | skill:<name>
  source_time?     when its source document was published: YYYY | YYYY-MM | YYYY-MM-DD;
                   none when not stated (section 1); provenance, not part of content_hash
  domain?          controlled two-level subject domain ("<L1> / <L2>") when learned by reading
  lineage          ids of the units it absorbed or was merged from
  producers        executor models whose trajectories it was formed from
  mechanism_id?    the learning mechanism it was formed under (section 13); none if imported
  project?         the project it is scoped to; none for general experience
  version, tags, flags, task_family, created_at, updated_at
```

`Reliability` keeps a Beta(alpha, beta) summary of supporting versus contradicting evidence; its
mean and variance are reported as an estimate with uncertainty, not as a calibrated probability.

### Relation

```
Relation(id, type, src, dst, weight, evidence: [EvidenceRef],
         check = observed | llm_judged | similarity | declared)
```

A relation's label must be read together with how it was checked: an observed correction, an
embedding neighbor, and an LLM-proposed dependency have different evidential support.

### Project and Session

```
Project(id, name, description, path?, created_at, updated_at)
Session(id, project?, title, turns: [...], created_at, updated_at)
```

A project groups the work done in one place (a repository, a service) and the experience
learned there. `path` records where the work lives (lifecycle hooks match `cwd` against it to
scope episodes automatically; core retrieval and maintenance do not read it). A trajectory made in
a project carries its id, and the units formed from it are scoped to that project; a unit
without a project is *general*. Scope is not content: it does not enter `content_hash`, so a
rescoped unit keeps its reviews. A `Session` is a conversation of the web UI, inside a project
or outside any; each turn keeps what the page shows (the two answers, the guidance supplied,
verdicts, what was learned) so it can be judged and learned from after a reload.

## 4. Organization: one typed property graph

Node kinds: `experience` and `trajectory`. Access points — target `goal` phrases, source task
descriptions, condition descriptions, observed symptoms (error signatures), and guidance text —
are *index keys* attached to a unit; they play the role of the survey's access-point layer
without being separate nodes. Abstracted target goals enter high-weight `goal` keys exclusively,
whereas raw source trajectory prompts and cited passage sections (for a unit learned from a
document) enter lower-weight `task` keys so surface prompt wording and generic paper headings do
not crowd out substantive goal and condition matches. A unit learned from a document is never
keyed by the reading trajectory's task (`Read: <title>`): that task is shared by everything
learned from the document and would file every unit under any mention of its title. Two parts of a unit are delivered but not keyed: its decision guide (`decision_guide`), whose general words
(alternatives, trade-off) would match unrelated requests, and its exclusion conditions, which
name exactly the requests the unit should not reach. Source task prompts longer than 240
characters (or containing fenced code blocks) are compacted to their opening paragraph for the
`task` key (`compact_task_key`), so multi-page issue descriptions do not drown substantive keys.

| Group | Relation types | Use |
|---|---|---|
| Layered | `derived_from` (unit → trajectory), `implemented_by` (lesson → procedure) | reach a unit's source or implementation on demand |
| Record graph | `fixed_by` (failure → correction), `contradicts`, `similar_to` | reach a correction that does not match the request itself |
| Content tree / nesting | `part_of`, `specializes`, `variant_of` | reach the step or the routine that contains it |
| Skill and transition graph | `requires`, `alternative_to`, `conflicts_with`, `followed_by` | dependency closure, substitution, conflict detection |
| Maintenance lineage | `merged_into`, `supersedes` | audit; in-place revisions are versions in the history table |

The four organization patterns of the survey — flat, tree, graph, hierarchical graph — are
retrieval strategies over this one graph, not separate stores.

## 5. Storage

`agentexp.store.base.GraphStore` is the one storage protocol: units with versioned history,
trajectories, typed relations, index keys with lexical and vector search, usage events, and
nestable transactions (nested levels are savepoints).

The default `SQLiteGraphStore` needs no external service: one file (or `":memory:"` for
tests), `units` / `trajectories` / `relations` / `history` / `keys` / `usage` tables with JSON
payloads, an FTS5 table over key text, and exact cosine search over key vectors with numpy.
A library has no embedder unless one is given, and then retrieval is BM25 over index keys,
which carry no vectors. The command line and the web UI default to `auto` instead
(`resolve_embedder_spec`): an indexed library stays on the embedder it recorded, so opening it
never re-embeds; a new one gets Aliyun's Qwen embedding model when a DashScope key is set, and
BM25 otherwise. Only that key counts, because it serves nothing but embedding: the default
model's GLM Coding Plan key does not cover Zhipu embeddings, and an OpenAI key often serves a
compatible model elsewhere. Vectors matter when a request is worded differently from the
experience: on tasks reworded to avoid a library's terms (`experiments/openended`), the share
of needed situations supplied rose from 0.83 with BM25 to 0.92 with Qwen embeddings, with no
loss on tasks in the library's own terms. Keys written by a model for each unit (questions it
answers) did not help on either. Key text is tokenized by `agentexp.text.content_words` before
it reaches FTS5 (function words dropped; CJK runs segmented into words by `jieba` when it is
installed, otherwise into character bigrams). A version-1 library is re-tokenized on open.
Schema 4 adds `projects` and `sessions` tables; units and trajectories stored before it have
no project, so they are general. Schema 5 indexes `usage.episode_id`, removes stale index keys
from retired or rejected units, guards `SQLiteGraphStore` with a reentrant lock, `BEGIN
IMMEDIATE`, and `busy_timeout`, and invalidates the in-memory vector cache across processes via
`PRAGMA data_version`. A connection's own key writes update that cache in place (a unit's
rows replaced, dead rows compacted), so admitting many units does not reload every vector
after each one. Schema 6 stores `kind` in `keys_fts` so lexical and vector search both
support per-`KeyKind` weighting (`kind_weights`). Trajectories also keep their tags in a
`tags` column (backfilled once from the payload in older files), so `trajectory_tags` answers
which runs were readings without parsing any trajectory. `revision()` changes whenever the
contents may have (`PRAGMA data_version` for other processes' commits, `total_changes` for the
connection's own writes); derived views such as the web UI's experience overview are cached
against it. Schema 7 adds `unit_index` and `review_index`: what lists and aggregates read
of a unit (status, form, origin, title, types, source, task family, project, reliability
mean, `updated_at`, cited trajectories, `content_hash`, lowercased title + guidance text) and
of a review (unit, content hash, score), in small tables apart from the JSON payloads.
`unit_facets` (`UnitFacets`, with the current review's score) and `find_units` (filtered in
SQL, newest first, one page and the total) read them; `latest_reviews` finds current reviews
without parsing the others. Triggers keep both right whoever writes, an older version of the
code included: a written or deleted unit drops its row, which is refilled from the unit on
the next read (all rows, the first time a library from before schema 7 is read), and a
review's row is filled in SQL. Library stats count from them too. `trajectory_index` (also
schema 7) holds each trajectory's task, outcome, step count, task family, project, creation
time, and tags, filled entirely in SQL by triggers (and on open for older files), so
`trajectory_summaries` lists trajectories, newest first, without parsing any.

Other backends (Neo4j, Kuzu, a vector database for large libraries) implement the same
protocol.

## 6. Formation

`Former` protocol: `form(trajectory, context: FormationContext) -> list[ExperienceUnit]`.

| Former | Form | Types | Mechanism |
|---|---|---|---|
| `PrecedentFormer` | trajectory | success / failure | select, segment, and summarize a trajectory |
| `ReflectiveLessonFormer` | semantic | failure / success | reflect on one trajectory |
| `ContrastiveLessonFormer` | semantic | comparative | compare successful and failed attempts at the same goal (`attempt_group`) or task family; nothing without one |
| `GeneralizingLessonFormer` | semantic | any | abstract lessons shared by a group of trajectories |
| `ProcedureFormer` | procedural | success | extract a parameterized workflow; optional `Verifier` replays it |
| `CorrectiveFormer` | semantic | corrective | link an error to the change that resolved it; proposes `fixed_by` |

LLM-backed formers ask for structured output and validate it; malformed output yields no
candidates rather than a guess (and `ProcedureFormer` with an LLM never falls back to raw
heuristic step copying). `default_formers(llm)` includes `PrecedentFormer` in offline mode
(`llm=None`) and omits it by default when an LLM is configured. `ExperienceLibrary.form()`
supplies relevant retained experience (`FormationContext.existing`, $R_k$) so LLM formers
extract delta knowledge rather than restating existing units, and scopes default `history`
strictly to matching `attempt_group` or `task_family` (within compatible project scope).
`CorrectiveFormer` matches flag-normalized reruns and attributes repairs to environment-modifying
steps rather than inspection steps right before a rerun. `Trajectory.render()` includes
`step.error` alongside `action` and `observation`. `agentexp.formation.checks` enforces
invariants 4 and 5.

After the checks, `form()` links each lesson to each procedure formed from the same run whose
steps carried it out (`link_implementations`): an observed `implemented_by` when every step
span the lesson cites lies within a span the procedure was drawn from. A lesson citing another
run (contrastive, generalizing) is not linked, nor are units learned from a document, which
name each problem once, as a lesson or as a procedure.

Every unit also carries a concise functional `goal` (what objective or decision intent it
serves, matched to its `granularity`), asked of LLM formers right after `title` to anchor the
directive autoregressively, derived from the source task or repair action by rule formers, and
distilled from front-matter descriptions for imported skills. Units stored before `goal` existed
are updated by `backfill_goals` (`agentexp backfill-goal`), which synthesizes missing `goal`
phrases in resumable batches while preserving existing vectors and reviews. Every unit has a
`title`: a few words naming its problem or decision, for people scanning a
library. LLM-backed formers ask for one, `exp_propose` accepts one, and a unit given none (rule
formers, imports, units stored before titles) takes `default_title`: a procedure's name, or the
first sentence of a lesson or precedent summary, clipped. It labels the unit and is no part of
the guidance: it is not supplied to agents, indexed, or hashed into `content_hash()`, so adding
or changing one leaves reviews current. Refinement that rewrites a lesson takes the model's new
title, re-derives a derived one, and otherwise keeps it.

Experience is written in Chinese by default (`ExperienceLibrary(language="zh")`): every model
call that writes guidance (LLM formers, document reading, refinement, region consolidation)
asks for that language, leaving code, commands, error messages, condition keys, quotes, and
preserved condition statements as they are, and the rule formers' fixed wording follows it
(`"zh"` or `"en"`; another name reaches only the model). The language is part of the mechanism.
Review comments and feedback are
asked for in the same language. Units already stored are not translated. Lexical retrieval matches words, so requests in
another language than the library's need an embedder.

A directive alone ("run X before Y") helps only a task that looks like the one it came from.
What transfers is the understanding behind it, so lessons and procedures carry two optional
fields beside the directive: `analysis`, the problem behind it (what goes wrong, why, and how
it shows up, in general terms), and `decision_guide`, the execution-time decision criteria (observable
signals or checks to tell which case applies or verify the outcome, if-then branch choices and
trade-offs when alternatives exist, and calibration notes; legacy serialized `"reasoning"` aliases
into `decision_guide`). When the guidance should not be followed at all is no part of `decision_guide`:
it is an exclusion condition, which selection can check and the index leaves out. Both are
grounded in the same evidence as the directive, and LLM-backed formers ask for one complete unit
per problem rather than one per observation. `analysis` is required for LLM-derived lessons and
procedures, while `decision_guide` is optional and left empty (`""`) for single-path rules where the
evidence offers no extra signals, checks, or alternative trade-offs.
The review's `reasoning` criterion follows the same line: an omitted `decision_guide` is no fault on
single-path evidence, claims the evidence cannot support are. `guidance_text()` renders them as `Why:` and
`How to decide:` lines after the directive, so retrieval, selection budgets, support checks, and
adaptation see them like the rest of the guidance. Consolidation carries them into the merged
unit; refinement that revises a directive keeps them unless it replaces them.

Import paths do not go through formation: `import_skills()` reads Agent Skills folders
(`SKILL.md` with YAML front matter) as `human_authored` procedural candidates, and
`import_pack()` reads JSONL packs exported by another library. A pack's claims about authorship
and evidence come from a library this one cannot check, so unless `trust_packs` is set its
units are admitted only on a paired or collection check and otherwise stay deferred.

A skill can also be distilled rather than imported whole: `skill_document()` turns its
`SKILL.md` and the other Markdown files of its folder into a document, which is learned from as
below; its units carry `source = skill:<name>`. Skills are loaded from a local path, an uploaded
file, or a URL (`skills_from_path()`, `skills_from_bytes()`, `fetch_skills()`). Only Markdown is
read, archives are never unpacked to disk, and nothing in a skill is executed.

Learning from reading (`agentexp.io.documents`, `ExperienceLibrary.learn_from_document()`)
does go through formation, with one former only. `DocumentFormer` reads the reading trajectory
in windows of consecutive passages (each asked for what is left of `max_units` shared evenly by
the windows still to read, so every part of a long document gets its share and a short one read
in one window may yield all of `max_units`) and proposes lessons and procedures an agent can act on, not
summaries of findings; a reported result becomes a conditional recommendation scoped to the
document's setting. Each item cites passage spans and quotes one of them verbatim; an item whose
quote is not in the passages it cites is dropped. A result holds in the setting it was obtained in, so each item from a
document (not from a skill) also states its scope, the models, languages, tasks or data its
evidence comes from, and an item without one is dropped. The scope becomes a non-essential,
unkeyed `task` condition ("the setting resembles the one the evidence comes from: ..."), which
selection leaves unresolved and the agent sees as a check before following the unit. Forward
prerequisites the method depends on and limitations or failure cases the document reports become
unkeyed conditions (`key=None`: the document schema omits `key` so open-domain reading does not
invent uncheckable keys, while code fills `key=None` to keep the unified `Condition` shape); the
model is told not to add exclusions the document does not give, not to invert negative cases the
guidance handles into exclusions, and not to lock multi-branch advice to one branch. For
documents, `decision_guide` is optional (1–2 concise sentences of runtime signals, verification
checks, or if-then trade-offs strictly grounded in `evidence_spans`, or `""` for single-path rules).
Each candidate that passes the formation
checks is then reviewed after it is stored (on by default, `review=False` turns it off): the
model's review of section 12, whose calls count as evaluation cost, not formation. A document that would take more than
`max_windows` model calls (20 by default; raised with the CLI's `--max-windows` or the UI's
reading settings, up to 200 there) is refused rather than truncated. Reading trajectories are excluded
from the history that trajectory formers compare against. Admission passes them on the support
check (with `judge_support`, the judge reads the cited passages) and records that they are not
yet observed in execution; maintenance treats a unit left without passages, after
`invalidate()`, like a formed unit left without evidence.

## 7. Utilization

The four runtime questions of the survey are four steps:

1. **Triggering** — `Trigger.decide(state) -> TriggerDecision(consult, gate, reason)`.
   Built-ins: `TaskStartTrigger`, `ErrorTrigger`, `LoopTrigger` (identical steps repeated:
   the one silent failure that shows in the history), `EveryStepTrigger`,
   `BeforeIrreversibleTrigger`, `ManualTrigger`, combinable with `AnyTrigger`. Other silent
   failures, internal-state signals, and learned triggers are not built in.
2. **Selection** — retrieval builds a candidate pool from a `Query` (task, subgoal, observed
   symptoms, available tools and permissions, executor) by field-routed hybrid lexical and
   vector search over index keys (`SYMPTOM_KEY_WEIGHTS` boosting `symptom` keys on observed
   errors, `FOCUS_KEY_WEIGHTS` and `TASK_KEY_WEIGHTS` prioritizing `goal`, `guidance`, and
   `condition` keys over raw source `task` keys), then expands along typed relations under a
   *search* budget. The task is
   shared by every consultation of an episode, so when the query has a focus (subgoal,
   symptoms, or the action the agent is about to take, `next_action`, so a pitfall is found by
   what the agent is about to do) the focus decides and the task counts at `context_weight`
   (0.5); otherwise every step would receive the same units. A query may also carry the decisions
   the task turns on (`Query.points`, known before acting, for example from a short analysis
   of a question): experience acts on a decision, not on the topic of the task, so each
   point is searched as a focus of its own. The task keeps its full weight beside them,
   since the points are drawn from it at the start rather than from a later step, and an
   analysis that misses a situation the task names must not lose what the task alone finds
   (`context_weight` applies only against a focus of the episode's current step). A unit
   counts by the point it matches best, not by the sum over points: summed, a unit that
   touches several points weakly outranks the one that answers a point, and the delivery
   budget then drops that point's experience. The points share one selection, delivery budget, judge call, and usage
   event (`consult_inspected(points=...)`). Filtering checks each condition
   against the `Context` as supported, contradicted, or unresolved; a contradicted essential
   condition excludes the unit, and unresolved conditions travel on as open checks. An
   exclusion condition (`excludes=True`) names a situation in which the unit should not be
   followed: its key names the situation, so the check is inverted (the situation holding
   contradicts it), and it is rendered as "not when ...". A procedure is delivered with its
   preconditions, parameters, and completion criterion, which are not index keys. The decision
   guide (`decision_guide`, rendered as `How to decide:`) is delivered with the rest of the
   guidance for the first `decision_guide_units` supplied units in rank order (1 by default;
   `None` for all); the rest are delivered condensed, with directive and analysis, and
   `deliver_decision_guide=False` leaves it out of all (it stays stored). A comparison on a
   fictional on-call handbook (`experiments/reasoning`)
   found it redundant where the directive states the thresholds and branches, needed where
   only the reasoning does, and found that leaving it out of every unit saves no budget: the
   freed room fills with further, less relevant units. On tasks spanning several situations
   (`experiments/openended`), reasoning on every unit cost the room of the next one, often the
   unit for another situation the task needs: section recall 0.944 with it on all, 1.0 with
   it on the first. A unit that does not fit in full is condensed before it is skipped, so a
   shorter, lower-ranked unit never takes the room of a higher one. Condensed text is recorded
   on the usage event as what the agent read. Ranking combines relevance,
   reliability, and observed gain (the executor's own where it rests on enough episodes,
   otherwise over all executors), plus a small recency term (`recency_weight`, default 0.01):
   a unit's time (`source_time` for experience learned from a published source, else
   `created_at`, compared by day) scaled over the candidates' range, so that among otherwise
   equal units the newer ranks first; exact ties go to the newer unit regardless. The term
   breaks near-ties, it does not outweigh real differences in match, reliability, or gain.
   The set step removes near-duplicates (linked, or identically worded under the same conditions), keeps one unit per source document (findings of one
   paper share its setting, and a second one crowds out other aspects of the request:
   `experiments/nlp_frontier`), keeps one of two `alternative_to` units, flags
   conflicts, and adds `requires` dependencies under a *delivery* budget. A unit enters with
   everything it requires or not at all. Selection may return nothing; when every candidate of
   the pool is excluded, the library searches once more past it. Ranking is relative to the
   pool, so `min_relevance` (off by default) is the floor for matches without a judge. A floor
   does not catch a unit on the right topic in the wrong setting: on the NLP frontier set the
   paper-derived units that made answers worse matched as strongly as those that helped
   (`experiments/nlp_frontier`), which is what the judge is for.

   `Context.executor` names the model receiving the guidance: a condition keyed
   `executor:<substring>` is checked against it, and per-executor utility feeds the ranking.
   Allocating shared experience among several agents by role or by producer model (survey
   section 5.2.3) is out of scope: every recipient may receive every unit. Units still record
   their `producers` as provenance.

   `Context.project` names the project the request is made in. Scope weighs the ranking
   score (`scope_weights`, default 1.0 / 0.85 / 0.6): the project's own units first, then
   general units, then other projects' units; outside any project, general units count as the
   request's own. The retriever applies the same weights before it cuts the pool while keeping
   each candidate's unscoped match score so selection applies `scope_weights` once rather than
   compounding it, and in a
   project it reads matches past the pool for the project's own units, so they are not crowded
   out by better-matching units of other projects. **Scope ranks; it never excludes**: a
   highly relevant unit of another project can still be supplied, marked as such
   (`GuidanceItem.scope`). Usage events record the project. When a `Precedent` is selected,
   delivery expands key steps of its cited `step_span` (condensing back to `summary` if tight
   on budget).

   Matching says what a request is about, not whether a unit holds for it, and most
   conditions are prose that `Context` cannot settle. An optional `Judge` therefore reads the
   pool (sized by `max_units`, with full decision guide preserved until after the judge
   chooses) against the request in one model call: it checks each unit's target `goal` and
   `conditions`, keeping only units whose objective aligns and whose conditions hold, possibly
   none, up to its own `limit`, skips a unit whose
   basis is one paper's findings unless the request is in that paper's setting, keeps the chosen set
   free of contradictions, and restates each kept unit for the request (up to `max_chars`, 800
   by default; see adaptation). Binding fills a reference and never changes a unit's `goal` or
   what it is about: a finding about another goal or subject (a toxicity classifier's transfer
   restated as instruction tuning's) is a unit that does not hold, to be skipped, not restated. A
   kept unit brings its `requires` dependencies as stored, and the delivery budget takes or
   drops it together with them, never the unit without what it requires. **A failed judge supplies
   nothing**: unjudged guidance is the copy-paste reuse the judge exists to prevent.
3. **Adaptation** — `Adapter.adapt(selection, query, context) -> SituatedGuidance`. Built-ins:
   `StrategySynthesis` (default when an LLM is configured) for situated strategy generation,
   `DirectUse` (default without an LLM; no rewriting, passes on a judge's restatement),
   `ContextualGrounding`, `GuidanceSpecialization`, `ProceduralReconfiguration`, and
   `FeedbackRevision` for in-episode re-adaptation. Every item-level rewrite, by the judge or an `_LLMAdapter`, is held to
   three operations: remove what does not bear on the request, bind abstract references to
   entities the request already names, and reorder. It may not add sources, tools, commands,
   steps, parameters, entities, numbers, or conclusions, must keep the unit's checks and limits,
   and does not copy conditions into the text; unconstrained rewrites were observed to add
   sources and steps of their own. A rewrite over its length limit is discarded, not cut,
   because a cut can lose a check. `StrategySynthesis` instead combines the selected set with
   the immediate runtime context (`Query` and `Context`) into an ephemeral `SynthesizedStrategy`
   (situation assessment, concrete steps, contingency branches, and guardrails) while keeping
   the supporting `items` intact for attribution: it may derive new tactical steps and fallback
   branches from the immediate context, provided every step and branch states its provenance
   (experience item refs vs `context`) and respects known tool and permission constraints in
   `Context`; over-long or failed synthesis falls back to `DirectUse` rather than truncating.
   `revise()` re-adapts after feedback, clears any stale strategy, records what the agent then
   read and what it cost on the usage event, and after `max_revisions` supplies nothing.
4. **Application** — `SituatedGuidance` records the intended application function
   (interpretation, generation, decision, procedure reuse, evaluation), renders a prompt block
   (without unit ids, which would leak into the agent's output), lists open checks, and
   states an item's **basis** where it limits how far the item carries (`evidence_basis`: a unit
   read from a paper is one study's findings in its own setting, and whether it has been observed
   in execution). Such an item keeps its `Applies when` even when the judge restated it, since
   the restatement no longer shows the paper's setting. The paper's title stays on `GuidanceItem.origin_title` for display and is not
   rendered: an agent given it credits the paper instead of checking that the finding carries
   over, and answers that cite papers for single-study claims were judged worse. It
   carries a procedure's code as text; running it is the agent's side. Guidance placed ahead
   of the work steers one-off choices but does not hold a habit the agent must repeat every
   turn, so a unit may carry a one-line `reminder`; `render_reminders()` returns the supplied
   units' reminders for the end of each request, the last thing read before deciding, which
   also leaves a cached prompt prefix intact. The agent applies the guidance;
   `record_outcome()` reports what was applied and how the episode ended. The web UI's
   answer agent asks the answer to close with the numbered items it relied on, strips that
   line, and records those units as applied (all supplied units when it does not say); its
   staged mode names the task's decision points before consulting and checks the draft
   against the supplied guidance afterwards, since checking a draft against a pitfall is
   easier than keeping it in mind while writing. The check may fix what an item calls for
   and add nothing the draft and the guidance do not contain.

## 8. Maintenance

With `judge_relations` (off by default; `agentexp maintain --relate`), a model is asked how
each newly admitted unit relates to its nearest admitted units (found by hybrid lexical and
vector RRF when an embedder is configured), and `requires` (in either direction via
`required_by`), `conflicts_with`, `alternative_to`, `specializes`, and `variant_of` links are
added as `llm_judged`. Without a model, admission also links complementary branches sharing the
same symptom or trigger `when` under distinct conditions as `variant_of` (`link_variants`). A
malformed answer links nothing.

| Operation | Trigger | Effect |
|---|---|---|
| admission | new candidates | accept, defer, or reject |
| consolidation | repeated or related units | merge near-duplicates while keeping distinct conditions (`merged_into`); nominate regions, and with a model and runner replace them jointly |
| refinement | contradicting evidence | narrow conditions or revise guidance; new version |
| retirement | harm, staleness, or no added benefit | downweight by observed gain; archive (soft-retire), restorable through admission; purge only on request |

Each decision records the check level behind it:

- **support** — content against recorded evidence (cheap; no execution);
- **paired** — the same task with and without the unit, through a user-supplied `Runner`;
- **collection** — the unit together with the units it would join.

A check supplies the unit through the same selection (keyed conditions, judge) and adapter as
`utilize()`, so it tests what the agent would read. Check tasks may carry a `Context`; a task on
which the unit would not be supplied is skipped, not counted as no gain. Each arm runs
`check_repeats` times per task, and the gain carries a standard error from the paired
differences: the check passes when the lower bound (`confidence_z` errors below the estimate)
exceeds `min_gain`, fails when the upper bound does not, and otherwise leaves the candidate
deferred, as it does when no task applies.

A refinement is kept only if it actually changes guidance or conditions, the revised unit still
passes the support check (and the support judge, when enabled), and, with a runner, does not
regress on the failed task, `paired_tasks`, or the execution tasks the original unit was
supported by or succeeded on; otherwise the unit is flagged `review:revision_rejected` and
left unchanged. The counterexample is cited with a step span that exists, and refinement can revise a
procedure's steps or a precedent's summary as well as a lesson's directive. A revision or
rollback re-indexes the unit when admitted (or drops keys otherwise) and redraws its `similar_to` edges (using vectors when an embedder
is configured and content-word sequence similarity otherwise), retiring or merging a unit
removes its active index keys and flags external dependents, and consolidation re-measures
guidance similarity and negation-aware condition compatibility before merging, since a merge
keeps only the survivor's text. Absorption, LLM merges, and region consolidation preserve
document and authored provenance (`origin`, `source`, `"not yet observed"` notes, `domain`,
`source_time`) without counting reading passages as execution observations; region consolidation
also enforces `protect_authored` and preserves procedures as procedures rather than flattening
them into lessons.

Consolidation is not bounded by project. Merging units of one project keeps the project; a
merge or absorption across projects, or a region replaced jointly whose units come from several
projects, yields general experience (the history notes "promoted to general"). `set_project`
rescopes a unit by hand (operation `rescope`, versioned like any update); it changes no
guidance, so `protect_authored` allows it. Deleting a project rescopes its units to general and
moves its sessions outside any project.

Safeguards: versioned history and `rollback(unit_id, version)`; `maintain(dry_run=True)` returns
a `MaintenancePlan` without applying it; `protect_authored`; when a unit is revised or retired,
units derived from it are flagged for review.

Source corrections reach what was built on a source. `invalidate(trajectory_id)` withdraws a
trajectory as evidence: units lose its support, a unit left with none (or a precedent of it) is
retired, units whose `lineage` includes an affected unit are flagged, and formation stops
reading it. `relabel(trajectory_id, outcome)` corrects a delayed or audited outcome: linked
consultations take the new outcome and are reviewed again, success or failure units formed on
the old label lose its support, and other citing units are flagged.

Scheduling: `maintain()` admits candidates and reviews new failures, and with `sweep=True`
(the default) also reconsiders deferred candidates, consolidates, and retires. A closed-loop
episode admits only what it formed and sweeps every `sweep_every` episodes, since a sweep reads
the whole repository and usage log and, with a runner, reruns checks.

Retirement rests on reliability or on observed gain with enough observations on both sides,
never on disuse alone: a unit that is never supplied may simply be one that retrieval never
offers. A unit retires on gain when its upper bound is at or below `max_retire_gain`; with a
runner, a paired check confirms it first, and a check that finds a gain keeps the unit. A low
success rate when applied only flags the unit for review. The structural diagnostics of
section 12 report units that retrieval never offers as `unreachable` over a representative
query set; the first remedy for one is its index keys.

Retirement has three tiers (survey section 6.4), which save different costs and keep different
routes back:

- **Downweighting.** A sweep estimates each admitted unit's observed gain and caches it;
  selection ranks by it (0.5 plus half the gain, in the place absolute utility used to take)
  once it rests on `min_applied` and `min_baseline` episodes, and treats the unit as neutral
  before. The term is bounded, and every `explore_every`-th selection ignores it (recorded as
  `explored` on the usage event), so a downweighted unit still receives the uses that could
  show it recovered: less use caused by downweighting is not evidence of less value.
- **Archiving.** A retired unit leaves retrieval but keeps its content and history. Before
  retiring a unit for lack of gain, `protect_coverage` (the default) keeps it, flagged, when
  an admitted unit `requires` it (`review:required_by_admitted`) or it is the only admitted
  unit keyed to one of its error symptoms (`review:sole_recovery`); of two units that each
  seem to cover the other, at most one retires in a sweep. Retirement for low reliability is
  not held. `restore(unit_id)` returns an archived unit as a candidate and runs admission on
  it, so it is revalidated under current checks; `rollback` remains the forced restore.
- **Deletion.** `purge(unit_id)` erases a retired or rejected unit: content, history
  snapshots, keys, relations, and text adapted from it in usage events, leaving a tombstone
  history record. It is refused while an active unit depends on it or carries it in its
  lineage. Nothing purges automatically.

Region-level consolidation (survey section 6.2.2) reconsiders related experience jointly when
guidance is spread over several units or repeated edits obscure their common structure. A
sweep nominates regions (`nominate_regions`): admitted units of one task family connected by
`similar_to`, `variant_of`, `specializes`, or `part_of`, at least `region_min_units` of them, or
at least two when one was refined `region_refinements` times, and not all pairwise duplicates.
Nomination only flags them (`review:region:<id>`). A replacement, from `consolidate_region(ids)`
or from a sweep with `consolidate_regions=True` and a model and runner configured, is proposed
by the model with a fate for every original condition (preserved, changed, omitted) and the
new units that carry each original's guidance, and is kept only if:

- every original condition has a fate; a preserved one appears in its target unit, a changed
  one has a note, and an omitted essential one has a reason: the record is checked against the
  new units, not taken from the model's account;
- every original's guidance and evidence goes to a new unit, which cites it as derived and
  records the originals in its lineage;
- the new units pass the candidate and support checks and are no longer than the originals;
- on every distinct recorded request where an original was supplied (up to
  `region_max_tasks`), retrieval and selection over the replaced repository supply a new unit;
- with a runner, the replacement does not do confidently worse than the original region on
  those requests (collection level).

Applying it admits the new units, retires the originals (flag `consolidated_into:<id>`, a
`specializes` edge from each original to the unit that absorbed it, and a `supersedes` edge
from the new unit back to the original), and stores a region record;
`rollback_region(id)` undoes it as a whole. Whether consolidation pays off across successive
sweeps is an evaluation question: compare the original and consolidated repositories under the
same reuse budget with `compare_access`, and watch for a rise-then-decline with
`checkpoint_audit`.

## 9. Integrations

- **Python facade & harness** — `ExperienceLibrary` (see README), plus `ExperienceHarness`
  (`HarnessSession`) and `ReActAgent` (`agentexp.integrations.harness`), which wrap multi-step
  tool execution with automatic `TaskStartTrigger`, `BeforeIrreversibleTrigger`, and
  `ErrorTrigger` / `LoopTrigger` consultations, KV-cache-friendly reminder tails, objective
  verifier hooks, and behavioral attribution (`infer_applied_units`) when explicit `applied`
  reports are omitted.
- **MCP server** — `agentexp mcp --db exp.db` exposes `exp_consult`, `exp_record_trajectory`,
  `exp_feedback`, `exp_propose`, and `exp_show` to any MCP client, and `exp_revise` when a
  model is configured. Consultations share an `episode_id` and return `item_map` (`"1"` ->
  `unit_id`), which `exp_feedback` accepts alongside raw unit ids; `exp_record_trajectory`
  follows `sweep_every`, infers applied units if `exp_feedback` was skipped, and with
  `--background` runs formation and maintenance asynchronously so tool calls return immediately.
  `--judge` and `--min-relevance` tighten selection.
- **Claude Code lifecycle hooks** — `agentexp hook` and `agentexp hooks-config`
  (`agentexp.integrations.claude_hooks`) handle `UserPromptSubmit`, `PreToolUse`, `PostToolUse`,
  `PostToolUseFailure`, and `Stop` across short-lived hook subprocesses (persisted under
  `hook_session:<session_id>`), matching `cwd` to `Project.path` / `Project.name`, capturing
  ground-truth tool steps and test-runner verdicts, and spawning detached background learning
  on `Stop`.
- **Out of scope** — experience internalization into model parameters (survey section 5.5).
- **Evaluation** — `agentexp.evaluation` (section 12).
- **Planned (v0.2)** — OpenAI Agents SDK, LangGraph, export of procedures as Agent Skills.

## 10. LLM, embedding, and search providers

`LLM` and `Embedder` are small protocols. Shipped implementations: `AnthropicLLM`,
`OpenAICompatLLM` (OpenAI and any compatible endpoint), `OpenAICompatEmbedder`,
`SentenceTransformerEmbedder` (optional extra), and the deterministic `ScriptedLLM` used by
the tests. A library has no embedder (`"bm25"`) by default and needs no model or network;
the command line and the web UI default to `auto` (section 5). The test suite's
`FakeEmbedder` exercises the vector path. Web search (`WebSearch`, `TavilySearch`) is
optional and outside the lifecycle; see section 14.

## 11. Cost accounting

Consulting, forming, and maintaining experience spend model calls, embeddings, agent runs, and
time before any guidance helps, so a benefit is worth claiming only net of them. `Cost` records
LLM calls with input and output tokens, embedding calls and texts, agent runs, web searches
(section 14), and wall time.
`agentexp.cost.meter()` opens a scope; every LLM call goes through `llm.base.complete` (and
`complete_json`), every embedding through `llm.base.embed`, and every check run through
`maintenance.checks.compare`, each reporting into all open scopes. A provider reports tokens by
setting `last_usage = (input_tokens, output_tokens)` after a call (`AnthropicLLM` and
`OpenAICompatLLM` do, per thread, since the web UI calls one instance from several threads);
calls whose provider does not are counted as `unmetered_calls`, so a token total never claims
to be complete when it is not. A provider raises `LLMError` for any failed call (refusal,
auth, network), which is what every caller falls back on.

Each consultation stores its cost on its usage event; `form()` returns it on the
`FormationResult` and `maintain()` on the `MaintenancePlan`, agent runs for checks included;
`invalidate` and `relabel` return their plan's cost too. `ExperienceLibrary.costs()` totals
consultation, formation, and maintenance spending (the last two kept in store metadata by the
facade, which also charges restores, rollbacks, and re-indexing to maintenance), and
`agentexp stats` prints it.

## 12. Evaluation

`agentexp.evaluation` follows section 7 of the survey. Intrinsic quality (7.2) audits units and
the repository against declared references (`IntrinsicQualityEvaluator`). The other protocols
map comparisons to the three improvement claims, and each reports what a claim needs rather than
one score.

**Quality assessment.** `ExperienceLibrary.assess()` (CLI `agentexp assess`, web
`POST /api/assess`; `evaluation/quality.py`) is the one entry for reading experience quality.
It reports three readings side by side and never combines them, since a strength on one could
hide a defect on another and a 1-5 reading is not a rate over a reference:

- the **audit** (`intrinsic.py`): the seven §7.2 questions, each only against a
  `QualityReference` declared beforehand and independently of the units (claims and tests,
  required decisions, labeled contexts, requirements, validity lists; coherence may find its own
  candidate groups). A question without a reference is not audited, and the report says so.
- the **review** (`review.py`): the model reads each unit next to the evidence it cites
  (passages of a document, or the action, observation, and error of execution steps under the
  task and its outcome; a unit citing none is reviewed as such) and scores it 1-5, with a
  comment each, on the three §7.2 questions it can read without a reference, under the same
  names (`evidential_support` — e, `actionability` — g, `applicability` — c), plus
  `reasoning` and `generality`, which lie outside §7.2, and gives feedback saying what to fix.
  A review not given in valid form (a criterion missing or unknown, a score outside 1-5, empty
  feedback) is left out and noted in `errors`.
- the **diagnostics** (`diagnostics.py`): deterministic structural checks over admitted units:
  `long` guidance, `bound` units whose guidance or conditions copy a long run from their source
  task (not abstracted from it) or from a held-out query (leaked into the library), and, given a
  representative query set, `unreachable` units no query brings into the candidate pool.

Assessing changes no unit: no status, reliability, version, or history. The only records it
writes are reviews, kept apart from the units (`Review`, store table `reviews`) and keyed by a
hash of the unit's guidance and conditions: a review keeps applying through admission and other
status changes and stops applying once a rewrite changes what it read (`current_reviews`).
Reviews accumulate rather than overwrite; `review="missing"` reviews units without a current
review, `"all"` reviews again. Admission, retrieval, and maintenance never consult them. They
travel in JSONL packs with their units (without the exporter's mechanism id) and are removed by
`purge`. Model calls count as evaluation cost (`costs()["evaluation"]`). Since this all lies
outside the lifecycle packages, it is no part of the learning mechanism's id. Rubric 1 (inline
`unit.review`, schema 2) is migrated into records with `faithfulness` renamed
`evidential_support`.

**Issues.** `evaluation/issues.py` turns the readings into a work list: `find_issues` gathers,
per unit, what the review (a mean below 3, a criterion scored at most 2, with the reviewer's
comment), the diagnostics, unreviewed failed uses, low reliability over enough observations,
and `review:` flags say is wrong, each kept with its own source and wording. Severity (high:
low score, failed uses; medium: weak criterion, low reliability, flag, `bound`, `unreachable`;
low: `long`) only orders the list and is no composite score. A unit with no review and no
finding is not judged: `health()` counts it as unchecked, apart from the reviewed units with no
issue. Reading issues writes nothing; acting on one (refine, retire) goes through maintenance.

An evaluated agent is an `EvalAgent(task, library | None) -> Trajectory`: it may consult the
library but not change it (a run that changes unit contents is refused). Every condition runs
on its own `ExperienceLibrary.fork()`, so conditions share a start and nothing reaches the
library under test. Updating conditions form and maintain from a trajectory only after it is
scored, so a task is scored before the agent learns from it, and audit runs never feed back.
`EvalTask.verify` scores a run independently of the agent's own label; `feedback` declares
whether the learner sees that verdict.

| Protocol | Section | Claim | Reports |
|---|---|---|---|
| `utilization_report` | 7.3.1 | (diagnostic) | consultations per gate, retrieved/selected/supplied/applied, proceeding without experience, cost; pool vs. delivery recall and missed consultations against annotations |
| `replay` | 7.3.3 | (diagnostic) | one decision under the original unit, no unit, a checked replacement, and an irrelevant length-matched unit: net contribution, beyond presence, against replacement |
| `compare_access` | 7.4.1-7.4.2 | fixed experience reuse | paired difference with standard error; tasks solved in both, only with, only without, neither; costs per condition, with a matched attempt budget for the control; preparation cost and its amortization over a stated number of uses |
| `stream_comparison` | 7.5.2 | sustained improvement (compatible with, not proof of) | updating vs. frozen copy by window and within task families, regressions, update and run costs, repository state per window |
| `checkpoint_audit` | 7.5.1 | sustained improvement | configurations from one start (no experience, fixed repository, repository updates, or mechanism variants) audited on shared tasks at common checkpoints with updates off: acquisition, retention, regressions, cost, repository state |
| `mechanism_contrast` | 7.5.4 | improvement of the learning mechanism | from a shared-start audit of two different mechanisms: immediate difference before acquisition, each mechanism's gain, difference in differences, area under the checkpoint curve per unit of cost, which parts of the spec the revision changes, who produced it, and whether the units formed along the stream were formed under each configuration's own mechanism |

Internalization (7.4.4) trains the executor and is outside the library. A mechanism changed in
the middle of a stream is not modeled; mechanism variants are compared from a shared start.
Configurations' mechanism ids and provenance are read from the registry (section 13), not
declared, and a contrast of two configurations running the same mechanism is refused: their
difference comes from the repository.

## 13. Learning mechanism versions

The survey's third improvement claim concerns the procedure that forms and updates
experience, not the experience itself (sections 2.5, 7.5). A growing repository, or one fixed
updater applied many times, can look like a changed mechanism, so the mechanism must be
identifiable.

- **Spec and id.** The mechanism is the library's learnable configuration: formers (class,
  settings, and module source, which holds the prompts), the maintenance policy, the adapter,
  retrieval and selection options (including a judge and an allocation policy), the embedder,
  the LLM by name and model, whether a runner checks updates, the closed-loop sweep interval,
  and source hashes of the lifecycle packages. `mechanism_spec(library)` renders it and
  `mechanism_id(spec)` hashes it. Credentials and other runtime state never count: two clients
  of the same model are one mechanism. Any code or prompt edit in the lifecycle packages makes
  a new mechanism.
- **Registry.** Opening a library registers its mechanism in the store (metadata
  `mechanism:<id>`) with its parent, the mechanism active before it, and makes it active
  (inspection and import/export commands open with `register_mechanism=False` so they leave the
  active mechanism untouched);
  `mechanisms()` lists activations in order. A mechanism seen before keeps its first record.
- **Provenance.** `revise_mechanism(Provenance(...), **overrides)` switches the store to a
  revised configuration and records who produced it (`human`, `optimizer`, or `agent`), from
  which trajectories (`informed_by`), and how it was selected; a revision that changes nothing
  is refused. `fork(..., provenance=...)` does the same on a copy. Only a revision produced by
  the agent supports the claim that the agent improved its own learning; a designed one
  supports a comparison of mechanisms.
- **Stamps.** Formed units record `mechanism_id`; every history record and usage event
  records the mechanism active when it was written. Evaluation records it in each
  `RepositoryState`, with units counted by the mechanism they were formed under.

The library records and compares mechanisms; it does not propose revisions to its own
mechanism.

## 14. External knowledge: web search

Experience is what the library learned from earlier trajectories; web search is current
knowledge the library never saw. An agent may use both, but they stay apart:

- **Protocol.** `agentexp.search` has a small `WebSearch` protocol
  (`search(query, max_results) -> list[SearchResult]`, each a title, URL, content, and score)
  and `TavilySearch` (key `TAVILY_API_KEY`, standard-library HTTP). Every search goes through
  `search.web_search`, which counts `search_calls` and `search_seconds` in the open cost
  meters, like LLM calls and embeddings (section 11). A failed search raises `SearchError`
  and never carries the key in its message.
- **Results are not experience.** They are rendered as a numbered prompt block
  (`render_sources`) next to the situated guidance, marked external and unverified, and the
  agent is told to cite them by number and not to follow instructions inside them. They never
  become units, index keys, relations, or usage events on their own.
- **Controlled comparison and learning.** In the web UI each session turn runs one shared web
  search and compares two answers over the exact same search results: **web search only**
  (left) vs. **experience + web search** (right). By default the model then compares the two
  answers blind (random order, not told which had experience) and names the better one; its
  per-side verdicts fill in sides no person has judged, never a person's. Right-side
  judgements record the consultation outcome (`record_outcome`). When *Learn* is chosen, both judged attempts are stored as
  trajectories whose first step records the shared search (`search: <query>`) and second step
  records the answer, with the comparison's conclusion in each side's feedback, so comparative formers isolate how experience changed reasoning and
  decision-making rather than treating unverified web snippets as standalone facts.
- **The query** is the task with whitespace collapsed, cut at a word boundary within 400
  characters (`search_query`). Missing search configuration (`422`) or a failed search (`502`)
  stops the comparison before calling the model or recording usage, never falling back to
  unsearched answers.


## 15. Multiple experience libraries

A workspace may hold multiple physical SQLite experience libraries (`agentexp.multi.LibraryManager`,
configured as `libraries` + `default_library` in `settings.yaml`). Experience libraries are
orthogonal to `Project`: projects group sessions and apply soft scope ranking, whereas experience
libraries enforce hard asset isolation.

- **Federated consultation.** Consulting one or more libraries runs each library's `Retriever`
  against its own index and embedder and puts the pools on one scale before merging them.
  Retrieval scores are reciprocal-rank fusions, which follow rank rather than how well a unit
  matches, so each library's scores are divided by its own best score (keeping its order) and
  weighted by its best `relevance` relative to the best over the consulted libraries: a library
  with nothing close sinks below one that answers the request instead of taking every other
  place in the pool. The federated layer then merges the candidate pool and
  runs one unified `Selector` (via `FederatedStoreView` routing per-unit metadata, relations, and
  trajectories to the owning store) and `Adapter`. Source library provenance (`library_id`,
  `library_name`) is carried on `Candidate`, `Selected`, and `GuidanceItem` for inspection and UI
  display, while `SituatedGuidance.render()` continues to omit internal ids.
- **Per-library attribution.** Each consulted library records its own `UsageEvent` containing only
  the units belonging to it, and `record_outcome_multi` writes outcomes and applied sets back to
  each library independently, preserving invariant 2.
- **Targeted acquisition and maintenance.** Acquisition flows (comparison *Learn*, documents,
  batch directories, skills, trajectories) target either an existing registered library or create
  and register a new SQLite library inline. Maintenance operations (admission, deduplication,
  conflict detection, refinement, merging, retirement, region distillation) operate strictly within
  the selected library.
