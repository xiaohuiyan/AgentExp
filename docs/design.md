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

### Five-tuple representation and orthogonal boundaries

An **experience unit** is described along five dimensions, $E_i = \langle o_i, g_i, c_i, e_i, r_i \rangle$
(extending the survey's $\langle g, c, e, r \rangle$ by separating the unit's target objective $o$ from its
applicability constraints $c$):

| Dimension | Field | Meaning |
|---|---|---|
| target goal $o$ | `goal` | Functional objective or decision point the unit serves, matched to its `granularity`. |
| guidance $g$ | `guidance` | What the unit tells the agent to do, avoid, check, or consult, why it holds, and how to choose among branches. |
| applicability conditions $c$ | `conditions` | Runtime trigger state, environment, tool, permission, and executor assumptions under which it applies, plus exclusions. |
| execution evidence $e$ | `evidence` | Pointers to the trajectory segments or source passages that support it, and to counterexamples. |
| reliability evaluation $r$ | `reliability` | How strong that evidential support is and how uncertain it remains. |

To prevent fields from collapsing into paraphrases of one another, three boundaries are fixed:

- **`goal` ($o$) vs. `conditions` ($c$).** `goal` names *what decision or functional objective*
  the unit addresses (e.g., differential test generation across program variants), free of
  runtime state; `conditions` names *under what situational, environmental, or tool constraints*
  the guidance holds (`when` and positive `Condition` items) or must be skipped (`excludes=True`).
  Formation and backfill prompts normalize goals as a task object plus an operation or
  decision. Two ways to evaluate image captions should share a goal. Generating captions
  needs a separate goal. A variable under decision belongs in the goal, while the value a
  unit recommends belongs in its guidance. Labels guide retrieval and may recur across units.
- **Directive vs. `analysis` vs. `decision_guide` vs. `excludes`.** Within semantic and
  procedural `guidance`, the directive (`Lesson.text` or `Procedure.steps`) states the action;
  `analysis` states the underlying problem mechanism (what goes wrong, why, and how it shows
  up); `decision_guide` states execution-time branch criteria (observable signals, verification
  checks, and if-then trade-offs when valid alternatives exist). When the unit must *not* be
  followed at all is never part of `decision_guide`: it is an exclusion condition
  (`excludes=True`) in `conditions`, checked during selection and omitted from positive index keys.
- **Form vs. outcome type.** Each unit has one of three **representational forms**:
  - **trajectory-level** — a *precedent*: a trajectory or segment kept for comparable situations;
  - **semantic-level** — a *lesson*: guidance stated so it can be read without replaying the source episode;
  - **procedural-level** — a *procedure*: reusable steps, parameters, preconditions, termination criteria, or code.

  Independently of form, units may be tagged by **type** — the outcome structure their guidance
  draws on: `success`, `failure`, `comparative`, `corrective`.

### Reliability vs. utility

**Reliability is not utility.** Reliability asks whether the guidance is well supported by
evidence under its stated conditions and is stored on the unit. Utility asks whether using it
pays off for a given executor and task; it depends on interaction context and is stored
separately as usage statistics keyed by `(unit, executor, task_family)`. Two estimates come
from those statistics (one record per episode, however often it consulted):

- `utility()` — the success rate of episodes that applied the unit, used to rank candidates;
- `utility_gain()` — the difference between episodes that applied the unit and comparable
  baseline episodes (stratified by `(task_family, error_triggered)`, and when `task_family` is
  unset compared only against counterfactual episodes where the unit was at least retrieved or
  considered), used by retirement.

A raw success rate cannot tell an unneeded unit on easy tasks from a helpful unit on hard tasks,
and comparing error-triggered recoveries against smooth error-free runs would penalize units
consulted only after failures. Both estimates remain observational because the agent chooses
what to apply; a paired check (section 8) provides interventional evidence.

### Origins and reverse-engineering research trajectories from documents

Where guidance comes from is recorded as `origin`: `agent_formed`, `human_authored`, or
`imported`. Skills that people write from their own practice are experience grounded in human
trajectories; they enter the library through import and admission (`origin="human_authored"`),
never through formation, and usually carry no recorded trajectory evidence.

Articles, papers, engineering reports, and postmortems are **distilled records of underlying
research or engineering trajectories** ($T_{\text{study}}$) already executed by their authors.
Reading a static document is *not* itself the experience-producing trajectory — paging through
paragraphs is text I/O with no decisions, interventions, or environment feedback. Instead,
learning experience from a document is **reverse-engineering the underlying study trajectory**
from its prose and forming experience over that reconstructed trajectory:

$$\text{Study trajectory } T_{\text{study}} \xrightarrow{\text{authored prose}} \text{Document } D \xrightarrow{\text{reconstruction}} \hat{T}_{\text{study}} \xrightarrow{\text{formation}} \{E_i\}$$

In a paper or technical report, the components of $\hat{T}_{\text{study}}$ are distributed across sections:
problem formulation names the task bottleneck and decision point (`goal`); baseline failures and
error analyses supply negative trajectories ($T^-$); proposed mechanisms supply positive
interventions ($T^+$); ablation studies supply controlled contrastive pairs ($T^+ \text{ vs. } T^-_{\text{abl}}$,
yielding `decision_guide` trade-offs); experimental setups fix the validity `scope`; and
limitations name failure boundaries (`excludes=True`). Two evidentiary states stay distinct:

1. **Source-study empirical support vs. local execution verification.** Within the authors'
   stated `scope`, a reconstructed trajectory distinguishes validated mechanisms from ablated or
   falsified baselines, anchored to verbatim source passages so claims cannot hallucinate beyond
   the text. Relative to *this* library's agent, however, nothing learned from prose has yet been
   observed in local execution: units enter with `origin="imported"`, `source="doc:<title>"`,
   and `Reliability(notes="Learned from a document; not yet observed in execution.")`. Once an
   agent applies them, local usage outcomes and utility are tracked like any other unit's, and
   invalidating the source withdraws support across every unit derived from it.
2. **Publication time (`source_time`).** Because a finding's age bears on whether its underlying
   assumptions still hold (model families, APIs, benchmarks), document-derived units record
   when the source was published as `source_time` (`YYYY`, `YYYY-MM`, or `YYYY-MM-DD`, never
   more precise than stated). It comes from caller metadata, else document metadata (HTML
   scholarly citation, Dublin Core, or article date tags; arXiv or ACL Anthology IDs in URLs or
   filenames), else an explicit publication date written in the text and verified against the
   source year. PDF file creation timestamps are ignored, and unknown dates stay `None` rather
   than guessed. Episodic and skill units leave `source_time` unset (their timestamp is
   `created_at`). Legacy units are backfilled deterministically via `backfill_source_times`
   (`agentexp backfill-source-time`) or explicitly dated by path fragment (`--venue ACL26=2026-01-05`)
   as versioned, rollback-safe updates.

### Decision points, coverage, and experience

Experience acts on decisions, not merely on topics. For any task request $q$ — whether producing
an open-ended technical answer $y$ or executing a multi-step plan in a trajectory $T = (q, h, f)$ —
the library describes a solution in one chain of terms: decision point → options → choice →
argument. Three things that "the structure of a response or plan" tends to blur are kept apart:

- **Decision points** $D(q) = \{d_1, \dots, d_n\}$ belong to the task $q$. A decision point is a
  place where the solution must choose among **options**: an approach (which method to use), an
  explanation (what is going on), or a criterion (how to tell that it works). Omitting it or
  choosing poorly degrades the outcome. Whoever solves $q$ and however they solve it, $D(q)$ is
  fixed by the task. No agent observes $D(q)$ directly; it works from an estimate
  $\hat{D}(q)$, such as the decision points a brief pre-task analysis names (`Query.points`,
  section 7).
- **Coverage** $C(y) \subseteq D(q)$ belongs to a candidate response or plan $y$: the decision
  points at which $y$ makes a choice. Headings, sections, and step order are presentation, not
  coverage. **Allocation** is how $y$ spends its room (length, attention, steps) across those
  points: coverage is the result, allocation the mechanism that shapes it.
- **Choices** are the substance of $y$: at each $d \in C(y)$, the option selected, with its
  rationale and details — right or wrong, shallow or deep.

On the unit side, `unit.goal` ($o_i$) names the decision point a unit attaches to, and the unit
is an **argument** at that point: for or against an option under `unit.conditions` ($c_i$).
Supplying experience to a task can affect $y$ in three ways:

1. **Deepen**: improve the choice at a point already in $C(y)$ — a better option, a sharper
   boundary, a non-obvious pitfall, a stronger rationale. This is where experience primarily
   pays off.
2. **Add**: extend coverage — a corrective unit names a point $d \in D(q)$ that the estimate
   $\hat{D}(q)$ left out.
3. **Crowd out**: shift allocation toward the points the supplied units touch, so that other
   points of $D(q)$ get no room and drop out of $C(y)$ — coverage shrinks even when nothing
   stated is wrong.

```
task q
 └─ decision points D(q)                     fixed by the task, the same for every solver
     ├─ d1 ── options {a, b, …}
     │    └─ unit e3 (goal ≈ d1): argues for b when <conditions>      (1) deepens d1
     ├─ d2 ── options
     ├─ d3 ── options
     │    └─ unit e5 (goal ≈ d3): argues against a when <conditions>  (1) deepens d3
     └─ d4 ── options   (missing from the estimate D̂(q))
          └─ unit e7 names it                                         (2) adds d4

solution / answer y
 ├─ coverage    C(y) ⊆ D(q): the decision points at which y makes a choice
 ├─ allocation  how y's room is spread across them
 └─ choices     at each d in C(y): the option chosen, rationale, details

what drives allocation decides whether (3) can happen:

 allocation led by the task (D̂(q))     allocation led by the units (a plan built around them)
   d1  ← e3                               steps around e3 ........ long
   d2                                     steps around e5 ........ long
   d3  ← e5                               d2, d4 get no room       (3) crowds out
   d4  ← e7
```

Coverage should be led by the more complete source and choices informed by the more specific
one. When the executor model already covers a task's standard decision points well and the
library holds point-level findings (e.g., research units distilled from papers), $\hat{D}(q)$
should lead coverage and allocation, and units should attach to their matching points; when the
library holds a complete, verified workflow for a task the model knows poorly, procedural units
may lead. In evaluation (section 12), a rubric item pairs a decision point with its expected
choice, whereas $\hat{D}(q)$ must name the decision points without their choices: drawn from a
task set's rubric, it would leak the expected choices into the run. Comparable notions are the
*Questions* and *Options* of QOC design-space analysis, the *Issues* and *Arguments* of IBIS,
answer-free checklist items, and, at the level of facts rather than decisions, QA nuggets.

The split also explains why a single metric misleads: checkpoint coverage measures $C(y)$
against $D(q)$ and catches crowding out (3); pairwise preference weighs the quality of choices,
where deepening (1) shows; checkpoints met only with experience count added points (2).

> **Empirical note (`experiments/nlp_frontier`, 60 tasks, 2026-12-11 run).** Answers given
> paper-derived experience through a plan synthesized around the selected units (the former
> `StrategySynthesis` adapter, since removed) met 12 checkpoints the answers without it missed
> (2) and missed 26 that those met (3), predominantly standard points (decontamination, PII
> filtering, GQA/MLA); coverage fell as more units were supplied.

What is built: `Query.points` carries a pre-task estimate into retrieval (the web UI's staged
mode derives it ahead of consultation, without the candidates in view). The `Judge` (section 7)
lists $\hat{D}(q)$ in the same call that selects units, keeping the query's points as given, and
attaches each kept unit to the point it argues at; a unit it attaches to none is not supplied.
When the query brought points, `SituatedGuidance` opens with $\hat{D}(q)$ so that it, not the
units, leads coverage and allocation. When it brought none, the judge's list is used for
attachment only and not rendered: a list drawn up with only the candidates in view leans toward
what they touch (in the web UI it turned into the units' topics rephrased as questions), and
leading coverage by it would invite (3) rather than prevent it. The rendered points are an
unnumbered checklist of questions, and each item names the question it bears on in words, not
by number: a numbered list of "decision points" with items keyed to it reads as an outline, and
answers copied it as their headings ("Decision point 1: … Choice: …"). Every adapter supplies
the units item by item; no adapter builds a plan around them.

## 2. Lifecycle

The library implements the four lifecycle functions of the survey as separate packages:

| Function | Package | Question | Output |
|---|---|---|---|
| Formation | `agentexp.formation` | What reusable guidance can be extracted from direct or reconstructed trajectories? | *candidate* units (`FormationResult`) |
| Organization | `agentexp.organization` | How is experience indexed and linked so later decisions find and interpret it? | typed index keys and graph relations |
| Utilization | `agentexp.utilization` | When and how should retained experience guide the current decision? | situated guidance $A_{k,t}$ (possibly empty) |
| Maintenance | `agentexp.maintenance` | What should be admitted, consolidated, refined, or retired over time? | versioned repository updates (`MaintenancePlan`) |

The closed loop of the survey maps directly onto `ExperienceLibrary`:

```
A_{k,t}    = Utilize(R_k, q_k, h_{k,<=t})   -> ExperienceLibrary.utilize(...)
(y_k, T_k) = Execute(q_k, R_k)              -> the agent (outside the library)
E_k        = Form(T_k, R_k, H_<k)           -> ExperienceLibrary.form(trajectory)
R_{k+1}    = Update(R_k, E_k, T_k)          -> ExperienceLibrary.maintain(candidates)
```

### Invariants

These follow from the survey's responsibility boundaries and are enforced by tests:

1. **Formation only proposes.** `form()` returns units with `status="candidate"`. Only
   maintenance moves a unit to `admitted`, `deferred`, `rejected`, or `retired`.
2. **Admitted-only consultation.** Only `admitted` units hold active retrieval index keys and
   can be returned by `utilize()`. Candidate, deferred, rejected, and retired units are
   invisible to online retrieval.
3. **Retrieval is not use.** Retrieval builds a pool; selection fixes the supplied set; the
   agent decides what to apply. Usage events count *retrieved*, *selected*, *supplied*, and
   *applied* separately, and only *applied* episodes with an outcome feed utility estimates.
   Each event records the exact version and adapted text read by the agent.
4. **Adaptation is ephemeral.** `utilize()` returns `SituatedGuidance` for the current decision
   without creating or mutating stored units. Turning an in-episode revision into retained
   experience goes through `form()` and `maintain()`.
5. **Grounding is checked at formation.** Every `EvidenceRef` must point to an existing span in
   the cited source record. Rewritten or distilled guidance is marked `derived=True` so it is
   not mistaken for a raw execution observation.
6. **Target goal and conditions are required.** Locally formed candidates (`formed_by` set)
   missing a target `goal` or applicability `conditions` are rejected at formation and at the
   support check of a `candidate`; headless or unconditional rules are the primary cause of
   spurious transfer. Legacy units (including deferred or admitted ones formed before `goal`
   existed, which sweeps re-check without requiring it), external packs (`pack:`), and directly
   imported unformed records without `goal` remain valid until backfilled. Imported skills carry
   `formed_by="import:agent-skill"` and always derive a `goal`, so they meet the rule too.
7. **Every update is versioned.** Maintenance writes an append-only history snapshot recording
   the operation, justifying `check_level`, active `mechanism_id`, and prior state, making any
   update reversible via `rollback()`. The sole exception is an explicit `purge()` of a retired
   or rejected unit (for privacy or decontamination), which erases payloads and history and
   leaves a tombstone.
8. **Authored skills can be protected.** With `protect_authored=True`, maintenance may retire
   or rescope a `human_authored` unit, but never rewrites its guidance or conditions.

## 3. Data model

All domain records are Pydantic v2 models in `agentexp.model`.

### Trajectory

$T = (q, h, f)$: the task request $q$, the step-by-step interaction history $h$, and outcomes
plus feedback $f$.

```
Trajectory
  id, task (q), steps: [Step(observation, action, thought?, error?)], output? (y)
  feedback: [Feedback(source = env | verifier | self | model | human, value?, text, step_span?)]
  outcome = success | failure | partial | unknown
  end = completed | terminated | budget_exhausted
  executor: Executor(model?, agent?, tools), environment: {...}, tags, task_family?, project?,
  attempt_group?, created_at
```

Self-assessed outcome labels (`source="self"`) are distinguished from independent verifiers or
environment signals (`env`, `verifier`, `human`) so formation and maintenance weigh them
appropriately. Feedback carrying a `step_span` evaluates those specific steps rather than the
overall episode outcome, and its span is validated on construction. Retries or parallel samples
on the same problem share an `attempt_group` to enable contrastive comparison. Erroneous
outcome labels discovered later are corrected via `relabel()` (section 8), never by mutating
stored trajectories silently.

### ExperienceUnit

```
ExperienceUnit
  id, form = trajectory | semantic | procedural   (derived from the guidance variant)
  title            concise human-facing label (filled via default_title if omitted; never indexed)
  goal     (o)     functional objective or decision point served, matched to granularity
  types ⊆ {success, failure, comparative, corrective}
  granularity = task | subtask | step
  level ≥ 1        abstraction level: 1 for experience formed, read, or imported; n+1 for a unit
                   abstracted from level n units (section 8); not part of content_hash()
  application? = interpretation | generation | decision | procedure_reuse | evaluation
  guidance  (g): Precedent(trajectory_id, step_span?, summary)
               | Lesson(text, analysis, decision_guide)
               | Procedure(name, description, steps, params, preconditions, termination?,
                           body?, code?, language?, analysis, decision_guide)
  conditions (c): Conditions(when, items: [Condition(kind, statement, essential, key?,
                                                     excludes)])
                  kind = task | environment | tool | permission | executor
  evidence  (e): [EvidenceRef(trajectory_id, step_span?, role = supports | contradicts,
                              derived, note)]
  reliability (r): Reliability(alpha, beta, check_level, label_source?, notes)
                   check_level = none | support | paired | collection
  reminder?        one-line habit reminder appended to the prompt tail while the unit is active
  status = candidate | deferred | admitted | rejected | retired
  origin = agent_formed | human_authored | imported
  formed_by?       name of the Former that produced the unit, if formed locally
                   (`import:agent-skill` for imported skills)
  source?          provenance when not formed from a local agent episode:
                   skills:<dir> | pack:<file> | doc:<title> | skill:<name>
  source_time?     publication date of a source document (YYYY | YYYY-MM | YYYY-MM-DD);
                   provenance only, excluded from content_hash()
  domain?          controlled two-level domain ("<L1> / <L2>") for document-derived units
  lineage          ids of units absorbed or consolidated into this unit
  producers        executor model names from source trajectories
  mechanism_id?    learning mechanism active when formed locally (section 13); None for external
                   packs and directly imported authored skills
  project?         scoped project id; None for general experience (excluded from content_hash())
  version, tags, flags, task_family?, created_at, updated_at
```

`Reliability` maintains a $\mathrm{Beta}(\alpha, \beta)$ summary of supporting versus
contradicting evidence; its mean and variance represent an evidential estimate with uncertainty,
not a calibrated probability of task success. `content_hash()` hashes `guidance`, `conditions`,
and non-empty `goal` (excluding `title`, `project`, `source_time`, status, and reliability) to
track whether reviews (section 12) still match the current wording.

### Relation

```
Relation(id, type, src, dst, weight, evidence: [EvidenceRef],
         check = observed | llm_judged | similarity | declared, note, created_at)
```

A relation's semantic `type` is always interpreted alongside `check`: an observed execution
repair (`observed`), an embedding neighbor (`similarity`), a human declaration (`declared`),
and a model judgement (`llm_judged`) carry distinct evidential weight.

### Project and Session

```
Project(id, name, description, path?, created_at, updated_at)
Session(id, project?, title, libraries: [...], turns: [...], created_at, updated_at)
```

A `Project` groups trajectories, sessions, and experience associated with one codebase or
service. `path` lets CLI/IDE lifecycle hooks map `cwd` automatically while core retrieval and
maintenance remain path-agnostic. Units formed from a project's episodes inherit its `project`
id; units with `project=None` are *general*. `Session` persists interactive web UI turns
(paired responses, supplied guidance, blind/human verdicts, learned units, and the turn's steps
with each model call's prompt, reasoning and reply) across reloads.

## 4. Formation

`Former` protocol (`agentexp.formation.base`):
`form(trajectory: Trajectory, context: FormationContext) -> FormationResult` (carrying candidate
`units`, proposed `relations`, source `trajectories`, `rejected` pairs with reasons, `errors`,
and metered `cost`).

### Trajectory formers

| Former | Form | Types | Mechanism |
|---|---|---|---|
| `PrecedentFormer` | trajectory | success / failure | select, segment, and summarize reusable trajectory spans |
| `ReflectiveLessonFormer` | semantic | failure / success | diagnose root cause and actionable rule from a single episode |
| `ContrastiveLessonFormer` | semantic | comparative | compare succeeded vs. failed attempts sharing `attempt_group` or `task_family` |
| `GeneralizingLessonFormer` | semantic | any | abstract shared patterns across multiple trajectories in a family |
| `ProcedureFormer` | procedural | success | extract a parameterized workflow; optional `Verifier` replays it |
| `CorrectiveFormer` | semantic (+ trajectory) | corrective (+ failure) | link an error step to the state-changing repair step that resolved it: a corrective lesson plus the failure precedent it fixes, joined by `fixed_by` |

- **Delta extraction and validation.** LLM-backed formers enforce structured schemas; malformed
  outputs yield zero candidates rather than heuristic fallbacks. `ExperienceLibrary.form()`
  passes relevant admitted experience in `FormationContext.existing` ($R_k$) so formers extract
  *delta* guidance rather than duplicating retained units, and restricts `context.history` to
  matching `attempt_group` or `task_family` within compatible project scope. `default_formers(llm)`
  uses `PrecedentFormer` with rule-based `CorrectiveFormer` and `ProcedureFormer` offline
  (`llm=None`), and with a model `CorrectiveFormer`, `ProcedureFormer`,
  `ReflectiveLessonFormer`, `ContrastiveLessonFormer`, and `GeneralizingLessonFormer`. A former
  given a model does not fall back to its rule-based output when the model's answer is
  malformed.
- **Candidates of the same run.** Formers run in order. `form()` passes the valid lessons and
  procedures proposed so far in `FormationContext.proposed`, listed in prompts apart from
  `existing` because they are not admitted. Single-trajectory formers do not restate them;
  `ContrastiveLessonFormer` and `GeneralizingLessonFormer` may, with evidence from several
  trajectories, so a candidate resting on one episode never displaces a better-supported one.
  `ProcedureFormer` sees only earlier procedures, so a workflow that implements a corrective
  lesson is still formed and linked.
- **Evidence minimums.** Contrastive and generalizing lessons must cite at least two distinct
  trajectories. A procedure needs at least two distinct actions. A model states an
  `excludes=True` condition only for a boundary the cited steps show.
- **Confirming a repair.** The next rerun of the failed command (option flags ignored) must
  succeed. Only if the command is never rerun may a passing rerun of part of a test suite confirm
  the repair: it must cover every test reported as failing (or, when the output reports none in a
  known format, name only targets the output mentions), and a step that modifies the environment
  must precede it.
- **Implementation linking and checks.** `agentexp.formation.checks` enforces invariants 5 and 6
  and rejects a lesson with no directive text.
  `form()` then runs `link_implementations`, adding an `observed` `implemented_by` edge from a
  lesson to a procedure formed on the same episode whenever every step span cited by the lesson
  falls inside the procedure's spans.

### Unit structure, titles, and language

- **Autoregressive goal anchoring and titles.** LLM formers generate `title` and `goal` *before*
  directive text so the target decision anchors the guidance. Rule-based formers derive `goal`
  from the task or repair action; imported skills take it from YAML front-matter descriptions;
  older repositories backfill missing goals in resumable batches via `backfill_goals`
  (`agentexp backfill-goal`). Every unit receives a concise human-facing `title` (falling back
  to `default_title()`).
- **Transferable reasoning (`analysis` and `decision_guide`).** LLM-derived lessons and
  procedures require `analysis` (the generalizable problem mechanism) and include optional
  `decision_guide` (runtime signals, checks, and multi-branch trade-offs; left `""` on
  single-path rules). `guidance_text()` renders them as `Why:` and `How to decide:` lines,
  after the directive for a lesson and between a procedure's description and its steps.
- **Language.** Experience is written in Chinese by default (`ExperienceLibrary(language="zh")`),
  leaving code, CLI flags, error strings, condition keys, and verbatim quotes untouched. The
  configured language is part of `mechanism_id`. Cross-lingual retrieval requires an embedder.

### Direct imports vs. skill distillation

- **Direct import (bypasses formation).** `import_skills()` loads Agent Skills folders
  (`SKILL.md` with YAML front matter) whole as `human_authored` procedural candidates;
  `import_pack()` loads JSONL packs exported from another library (kept `deferred` unless
  `trust_packs=True` or validated by a paired/collection check, since external provenance cannot
  be verified locally).
- **Skill distillation.** `skill_document()` compiles a skill folder's Markdown files (from a
  local path, upload, or archive URL without unpacking to disk or executing code) for
  distillation into atomic units carrying `source="skill:<name>"`.

### Learning from documents: reverse-engineering study trajectories

Document learning (`agentexp.io.documents`, `DocumentFormer`, `ExperienceLibrary.learn_from_document()`)
goes through formation to reconstruct actionable experience from written research or practice
(section 1):

- **Reconstructing self-contained decision units.** Rather than summarizing prose or copying
  paper-bound meta-caveats, `DocumentFormer` reconstructs one self-contained lesson or procedure
  per underlying problem/decision: its functional `goal`, plain-language mechanism and empirical
  comparison (`analysis`, naming compared approaches functionally without dangling pointers like
  *"this method"*, *"the authors"*, or *"in Table 2"* and defining paper-specific symbols inline),
  actionable directive or workflow, and ablation/branch trade-offs (`decision_guide`).
- **Scope, prerequisites, and failure boundaries.** Every unit distilled from a paper or article
  must state the empirical `scope` in which the finding was obtained (models, tasks, datasets,
  baselines); items without a scope are rejected, and `scope` becomes a non-essential `task`
  condition (`"任务场景接近证据来源：..."` in the default Chinese, `"the setting resembles the one
  the evidence comes from: ..."` in English). Method
  prerequisites (`excludes=False`) and reported limitations or failure cases (`excludes=True`)
  become unkeyed conditions (`key=None`, since open-domain literature has no closed environment
  key vocabulary).
- **Verbatim grounding and cost bounds.** Every candidate cites supporting passage spans and
  includes a verbatim `quote`; candidates whose quote does not appear in their cited passages
  are rejected. Stored candidates are automatically scored by `review` (section 12; billed to
  `evaluation` cost unless `review=False`). A document requiring more than `max_windows` model
  calls (default 20) is refused rather than silently truncated: `learn_from_document` raises
  `ReadLimitError`, and batch learning records a `DocumentError` for that item.

> **Current storage compatibility note.** Prior to separating a dedicated source-document table
> and two-stage study-trajectory reconstructor in code, `agentexp.io.documents.to_trajectory()`
> strips trailing bibliography/appendices and administrative boilerplate, segments the body into
> heading-annotated passages, and stores them in the `trajectories` table (`tags=["document"]`,
> `outcome="unknown"`). `DocumentFormer` scans section-aware passage windows alongside a
> document-level `<document_context>` anchor (section outline, abstract, and method overview;
> introduction and related work are left out, and a single-window document needs none) so cross-section
> symbols and mechanisms resolve consistently, while `EvidenceRef`, support checks,
> `backfill_source_times`, and `invalidate()` operate through the shared storage interface.
> Trajectory formers exclude `tags=["document"]` records from comparison history.

## 5. Organization: one typed property graph

The typed property graph contains experience, trajectory and decision point nodes.
Running `normalize-goals --apply` attaches each selected admitted unit to a decision
point through a membership edge. The point owns a single canonical goal key.
Distinctive context extracted from a previous label goes into nonessential task
conditions and shares the unit's condition index. Unprocessed units keep their
own goal keys. The SQLite backend expands matching points into member IDs before
rank fusion. Membership is stored separately from the typed `Relation` edges
between units and trajectories, so a point never consumes a delivery slot.

The optional SQLite member index is enabled with
`retriever_options={"decision_fusion": True}` on the library or
`Retriever(store, embedder, decision_fusion=True)`. For task and decision-point
queries it scores each member once before taking the shortlist. The index averages
unit-length vectors with weights 2 for the local or inherited goal, 1 for guidance,
and `3 * condition_weight` for applicability. Missing fields do not enter the
denominator. A query dot product with this mean gives the weighted cosine score.
The mean stays unnormalized. The ranker backfills sparse results from lexical
matches, omits the second condition boost and keeps the existing routing for
symptoms, step queries and stores without this index. Without usable decision
vectors it falls back to the usual retrieval path. The SQLite method
`search_decision_vectors(query_vector, nodes=True)` returns stored point IDs
directly for node search. Local changes, rollbacks and commits from other
connections invalidate the derived index.

SQLite schema 9 rebuilds the full-text table on the first open of an older
library. Each FTS rowid now matches its key sequence number. The existing
owner index locates affected postings during removal. Binding a member to
a decision point preserves unrelated keys and their vectors.

#### Independent member retrieval

SQLite schema 10 stores a derived `IntentProfile` and embedding for each
prepared member in `experience_intents`. The corresponding `intent_fts` row
is keyed by its sequence number. Removing the projection also removes the
posting. The title and positive task facets determine a versioned source hash.
The projection is outside the reviewed content. Independent grouping changes
membership edges without rewriting goal, conditions, guidance or review hashes.
The node name and optional description provide its search text. Edits preserve
the node ID and record its previous version. Membership moves are logged in
`decision_changes`. A node without members is removed from the active graph.

Intent extraction v2 asks for the user decision before an answer is known.
Chinese questions combine the subject, an action verb and its decision
variable. Applicability details remain in the separate condition channel.
The profile version controls rendering independently of the input hash.
Existing profiles without a version keep their original text until a new
preparation replaces both the text and its embedding in one transaction.

For task queries, set `retriever_options={"independent": True, "node_weight": 0.1}`.
Three unit-length embeddings contribute to a member matrix with weights 0.45
for the independent intent, 0.30 for guidance and 0.25 for applicability.
The available weights are renormalized for missing fields. Scoring uses one
query embedding for all channels. Search takes the top 60 direct candidates
(or more for larger requests), members of the top 20 nodes, and up to 30
lexical intent hits. It scores the union by member ID, blends node cosine
with the direct score according to `node_weight` (zero by default), and adds
at most 0.015 for lexical evidence. Up to 120 scored candidates can be
returned to the existing retrieval budget. Conditions are not boosted twice.
An optional `DecisionReranker` compares up to 30 candidates before the pool
cut. The model sees numbered title, situation and guidance excerpts in stable
ID order. Neither node labels nor initial ranks are in the prompt. Only a full
permutation is accepted. At weight w the raw score becomes
`(1-w) * raw + w * peak_raw * 61 / (60 + model_rank)`, with one-based ranks.
Scope is applied once, and direct relevance and condition fit are preserved.
The default search makes no reranking call.

For vector task searches, `guided_recall=True` keeps the first 30 hits and
fills the remaining slots from all prepared members by 0.60 guidance cosine
and 0.40 first-pass score. This additional guidance matrix is loaded lazily.
The default inspection budget becomes 48 on this path. Explicit smaller
budgets still apply, including to edge traversal. The extra ranks use the
stronger matching score for the similarity threshold, and retain the direct
similarity for selection. Selection metadata is fetched after the final cut.
The compact reranker compares short titles and situation excerpts and requests
the best 18 references. Valid shorter prefixes are accepted. Unlisted units
keep their initial relative order before rank blending. Repeated, invalid or
empty references cause a fallback to the first pass. This mode also works
without guided recall on the original 30 candidates.

For independent vector searches, `cross_recall=True` enables guided recall
and raises the default inspection budget to 60. It keeps the guided 48
and adds up to 12 members from as many previously absent decision points,
at most one per point. With lexical matching, a lazy in-memory index of
admitted members' `conditions.when` adds up distinct shared words and CJK
bigrams weighted by inverse document frequency. The weighted mean of the
three unit vectors can have a smaller norm when the fields use different
wording. To retain paraphrases, compare the lexical bonus with half the
gap between cosine similarity to the mean vector and its original dot
product. Use the larger bonus, capped at 0.16, to prioritize only the
supplementary slots. Break ties by lexical evidence, then by stable ID.
This bonus does not count toward the similarity threshold. With no matching cues
or lexical matching disabled, half the slots favor direct similarity and
the rest use feedback from the first six distinct points as before.
Smaller explicit budgets still apply.

After a valid first ballot with more than ten candidates, cross recall
with lexical matching also measures this overlap within the shortlist.
The initial rank score receives 0.12 times the peak score per standard
deviation from the mean, clipped to two standard deviations in either
direction, before blending with the model. Among the first ten of the model
ordering, candidates sharing at most two distinct applicability terms
with the query keep positive lexical evidence but incur no penalty for
below-average overlap. At model weight 0.75 the
adjustment is bounded by 6% of the peak. Tied evidence has no effect.
The review gate uses the adjusted scores. This requires no index migration
and leaves the shared nodes and their rankings unchanged.

### Optional query rewriting

With `cross_recall`, a compact reranker and a vector embedder, set
`rewriter=QueryRewriter(llm)` to try alternative expressions of a single
task or decision. Before calling the rewriter, compare the original and
reranked top ten. With at most five common IDs, try rewriting. With six,
try it only if the tenth and eleventh scores differ by at most 1% of the
peak. A short list of 6–10 members is eligible too. With a stable list,
skip the extra model and embedding calls.

The rewriter sees only the query. It asks for a technical
paraphrase and an application scenario. They are embedded in one batch.
Exact duplicates, invalid vectors, and expressions with cosine similarity
below 0.55 to the original are discarded. In the experimental
`--focused-rewrite` mode the rewriter also extracts verbatim spans for the decision and
constraints. Reject invented spans. Append missing spans and original
clauses containing negation or numbers to both expressions before embedding.
This cannot guarantee that a generated paraphrase is logically equivalent.

The following describes `QueryRewriter(llm, focused=True)`.
Each accepted expression retrieves up to 60 vector matches from the same
independent index. Fuse the lists by summing reciprocal ranks with an
offset of 10, weighting each contribution by similarity to the experience
itself so a strong parent alone does not dominate. Require a top-24 match
or top-40 support from both views.
Inspect at most five unseen members beyond the original 60.
An explicit search budget of 60 or less disables this extra path. With
no usable new members, keep the original ranking.

Freeze the first nine results, including their scores, after the ordinary
search and any optional review. Compare ranks 6–18, up to six further
members supported by the rewrites, and the new members on their guidance
against the original query. One call returns a relative ranking and a
separate ordered list of directly applicable results. The latter can
be empty and can include members outside the ranked prefix. Skip
pairwise review if the tenth result was in the initial top ten, appears
in either model list, shares at
most two query terms with its applicability text or leads the eleventh
result by more than 1% of the peak score.

Otherwise, take up to two directly applicable new members in order of
usefulness, skipping lower scope weights before counting slots. Compare
each directly with the tenth result. The model sees the query, the
first nine titles and two unlabeled excerpts. A challenger must provide
direct help (at least 2 out of 3) and score strictly higher. Confirm
a win by swapping the two excerpts and repeating the comparison.
Stop at the first confirmed win. Invalid, tied or inconsistent votes
cannot promote a challenger. Preserve all original scores and their
relative order. Insert at most two new results in total, using the
first eight guidance choices that are also directly applicable for
positions below ten. The default `--rewrite-query` option uses
the original two-expression prompt, unweighted top-15 or shared top-40
selection and rank-only shortlist with pairwise review.
`QueryRewriter(llm, pairwise=False)` bypasses pairwise review and focused matching.
With `QueryRewriter(llm, on_demand=False)` the previous unconditional
12-member expansion and score blending remain available. On invalid
comparison output, keep the original pool. This option adds at most one
rewrite call, one embedding batch, one guidance comparison and up to
four pairwise model calls per query.
It requires no stored aliases or changes to node membership.

### Supplemental query rewriting

Use `--supplement-rewrite` or `QueryRewriter(llm, supplement=True)` to run both
rewrite strategies on the same uncertain query. This mode requires on-demand
rewriting and pairwise review. Each route keeps a separate shortlist of up
to five additional members. The original route consumes the search budget
first. Shared members appear on both comparison lists and count once against
the budget. A budget of 65 or less skips the supplemental route.

The original guidance ranking keeps priority for both pairwise review and
tail slots. A new supplemental contender must be directly applicable and
in the top five of the second guidance ranking to challenge tenth. A direct
applicability judgment alone cannot lock tenth. A top-six guidance rank in
either list blocks supplemental challenges. Initial top-ten membership,
low term overlap and a clear score lead remain hard protections. Original
challenges use the original rule. Up to two comparisons are attempted in
total, each requiring a win under both presentation orders. The supplemental
tail requires direct applicability and a top-eight relative rank. Allow two
insertions overall, with one exception. If an additional winner takes tenth
and two primary matches already qualify for the tail, retain both primary
matches as well. A failed supplemental ballot leaves the primary
ranking available. This mode can add a second rewrite, embedding batch and
guidance ballot to the original on-demand path.

### Optional review

An optional second ballot (`review_weight`, default zero) compares actual
guidance for the first 18 items of the compact ordering, eight unselected
initial hits and two additional challengers, prioritizing the supplementary
guidance channel for the last two. References are assigned in reverse ID
order. The model must return 12 distinct valid references or all records
if fewer than 12 are available. The omitted records follow in the order of
the first blend. The resulting reciprocal ranks are scaled to the original
peak and mixed with that blend before applying project scope. A failed
first ballot skips the second call, and a failed second ballot retains
the first blend. With `on_demand=True`, a positive review weight is required.
Review runs only when at most four of the initial top ten survive in the
model's top ten and the score gap between positions ten and eleven after
blending is at most 0.6% of the initial peak. Shortlists with ten or fewer
items skip this call.

Set `expand_nodes=False`, `node_weight=0`, and `intent_lexical=False` to
measure the direct channel alone. Step and symptom routing use their original
indexes. Preparation and examples are in the
[organization guide](../src/agentexp/organization/README.md).
The four organization patterns of the survey — flat, tree, graph, and hierarchical graph — are
retrieval traversal policies over this single graph rather than separate stores.

### Multi-faceted index keys

To bridge the wording gap between how a unit was learned and how a later task arises, each
admitted unit (`agentexp.organization.keys`) is indexed under up to six `KeyKind` facets:

| `KeyKind` | Source on unit | Indexing role |
|---|---|---|
| `goal` | `unit.goal` | High-weight primary intent anchor matching task focus and `Query.points`. |
| `guidance` | `unit.guidance_text(decision_guide=False)` | Directive and `analysis` text (`decision_guide` is excluded so generic trade-off vocabulary does not match unrelated tasks). |
| `condition` | Positive task context with runtime hints, or an explicitly extracted task profile | One key per unit. Exclusions and the document's evidence background stay out of the key. The selector checks the original conditions. |
| `task` | Compacted source task prompts (`compact_task_key`, $\le 240$ chars, code fences stripped) or cited document section headings | Low-weight provenance context; generic `Read: <title>` headers on document records are skipped so every unit from a paper does not match mentions of its title. |
| `symptom` | `step.error` strings inside cited trajectory spans | Boosted heavily on error-triggered consultations (`SYMPTOM_KEY_WEIGHTS`). |
| `tag` | Plain `unit.tags` (without `:` namespace prefixes) + `unit.domain` | Subject-domain and user tag filtering/matching. |

After rank fusion, the retriever scores the candidate's own condition key against
the query parts. This helps distinguish experiences sharing a decision point.
The default condition weight is 0.35. See [condition indexing and reranking](../src/agentexp/organization/README.md#applicability-and-retrieval).

### Typed relations

| Group | Relation types | Use |
|---|---|---|
| Layered | `derived_from` (unit → trajectory), `implemented_by` (lesson → procedure) | trace provenance or jump from a principle to its executable workflow |
| Record graph | `fixed_by` (failure → correction), `contradicts`, `similar_to` | reach corrective experience that does not share surface wording with the failure |
| Content tree / nesting | `part_of`, `specializes`, `variant_of` | navigate hierarchical routines and conditional branches; `specializes` also joins a level n unit to the level n+1 unit abstracted from it |
| Skill and transition graph | `requires`, `alternative_to`, `conflicts_with`, `followed_by` | dependency closure, mutually exclusive choice pruning, conflict flagging |
| Maintenance lineage | `merged_into`, `supersedes` | audit trail across consolidations; in-place edits live in version `history` |

## 6. Storage

`agentexp.store.base.GraphStore` defines the storage protocol: versioned units, trajectories,
typed relations, lexical + vector index keys, reviews, usage events, projects/sessions, and
nestable transactions (implemented via SQLite savepoints). Alternative backends (Neo4j, Kuzu,
dedicated vector stores) implement the same protocol.

### Default engine (`SQLiteGraphStore`, Schema 7)

`SQLiteGraphStore` requires zero external services (single file or `":memory:"`):

- **Primary tables:** `units`, `trajectories` (with extracted `tags` column), `relations`,
  `history`, `keys`, `usage` (indexed by `episode_id`), `usage_units` (usage by unit),
  `reviews`, `projects`, `sessions`, and `meta` (schema version, gain cache, region records,
  selection counter, costs).
- **Denormalized read indexes:** `unit_index`, `review_index`, and `trajectory_index` store
  lightweight scalar columns. `review_index` and `trajectory_index` are maintained by SQL
  triggers and backfilled on open; `unit_index` rows are marked stale by triggers on every unit
  write and rebuilt on the next read. Paginated filtering (`find_units`), facet counts
  (`unit_facets`), current-review lookups (`latest_reviews`), and trajectory listings
  (`trajectory_summaries`) filter, count, and page in SQL; only the rows returned are parsed.

### Hybrid lexical and vector indexing

- **Lexical (FTS5 BM25):** Key text is normalized by `agentexp.text.content_words` (dropping
  stopwords; segmenting CJK via `jieba` when installed or character bigrams otherwise) into
  `keys_fts`, which stores `kind` alongside tokens to support per-`KeyKind` BM25 weights.
- **Vector (exact numpy cosine):** Optional in library mode (defaults to pure BM25 with zero
  network dependencies); CLI and web UI default to `auto` (`resolve_embedder_spec`), preserving
  any embedder already recorded in the database and selecting DashScope Qwen embeddings on new
  libraries when `DASHSCOPE_API_KEY` is present.

### Concurrency and cache coherence

Writes acquire a reentrant thread lock with `BEGIN IMMEDIATE` and `busy_timeout`. In-process key
writes update the in-memory vector matrix incrementally (replacing unit rows and compacting
tombstones without full reloads), while cross-process commits invalidate cached vectors (checked
by `PRAGMA data_version`) and UI views (by `revision()`: `PRAGMA data_version` combined with
connection `total_changes`).
Retiring or rejecting a unit immediately deletes its active rows from `keys` and `keys_fts`.

## 7. Utilization

Online utilization (`agentexp.utilization`) executes the survey's four runtime stages:

### 1. Triggering

`Trigger.decide(state) -> TriggerDecision(consult, gate, reason)` decides *when* to consult.
Built-ins: `TaskStartTrigger`, `ErrorTrigger`, `LoopTrigger` (detecting repeated identical
steps), `EveryStepTrigger`, `BeforeIrreversibleTrigger`, and `ManualTrigger`, composable via
`AnyTrigger`. Internal-state uncertainty triggers and learned triggers are left to callers.

### 2. Selection

Selection turns a `Query` and runtime `Context` into a bounded, conflict-checked set of units:

- **Field-routed retrieval and `Query.points`.** Hybrid BM25 + vector search routes query fields
  to weighted `KeyKind` profiles (`SYMPTOM_KEY_WEIGHTS` on errors; `FOCUS_KEY_WEIGHTS` and
  `TASK_KEY_WEIGHTS` prioritizing `goal`, `guidance`, and `condition` over raw `task` keys) and
  expands along typed relations within a *search* budget. When a step-level focus (`subgoal`,
  `symptoms`, or `next_action`) is present, the episode-wide task prompt is downweighted by
  `context_weight` (0.5) so successive steps do not retrieve identical units. When pre-task
  decision points (`Query.points`, $\hat{D}(q)$ from section 1) are supplied, each point runs as
  its own focus query alongside the full-weight task query, and each candidate takes the
  *maximum* score across points (never the sum, which would reward vague multi-topic overlap
  over exact per-decision matches).
- **Condition checking and ranking.** Each structured `Condition` is evaluated against `Context`
  (`tool:*`, `permission:*`, `fact:*`, `executor:*`) as supported, contradicted, or unresolved
  (inverted for `excludes=True` conditions, rendered as `"not when ..."`). Any contradicted
  `essential` condition eliminates the candidate; unresolved conditions travel forward as open
  checks. Remaining candidates are ranked by relevance, reliability, observed `utility_gain`
  (executor-specific when sample sizes suffice, else pooled; section 8), and a small tie-breaking
  `recency_weight` (default 0.01, comparing `source_time` or `created_at` by day).
- **Project scope (`Context.project`).** Scope scales ranking (`scope_weights`, default
  `1.0 / 0.85 / 0.6` for same-project / general / other-project units, applied once without
  compounding between retrieval and selection) and scans past the initial pool cutoff so
  same-project experience is not crowded out. **Scope ranks; it never excludes**: cross-project
  units that remain top-ranked are still supplied and labeled via `GuidanceItem.scope`.
- **Set curation and delivery budget.** Under the *delivery* character budget, selection drops
  near-duplicates, enforces **at most one unit per source document** (preventing multi-unit
  crowding out from a single paper), keeps at most one of any `alternative_to` pair, excludes the
  lower-ranked unit of a `conflicts_with` edge (recording the conflict), and pulls in `requires` dependencies atomically (a unit enters with
  all its dependencies or not at all). `decision_guide` is included in full for the top
  `decision_guide_units` (default 1) and condensed out of lower-ranked units to preserve
  multi-point coverage; units exceeding remaining budget are condensed before being skipped so
  shorter lower-ranked items never displace higher-ranked ones.
- **Optional LLM `Judge`.** Because lexical/vector similarity measures topic overlap rather than
  validity in context, an optional `Judge` inspects the candidate pool in one model call: it
  verifies `goal` alignment and prose `conditions`, rejects single-paper findings outside their
  `scope`, enforces mutual consistency and per-point non-redundancy (preferring fewer items over
  padding to `limit`), and restates kept units concisely for the request
  (binding references without altering `goal` or subject; an over-long restatement drops the
  unit). In the same call it lists the request's decision points $\hat{D}(q)$ (section 1; at
  most `max_points`, default 6, as questions without their choices, keeping `Query.points` as
  given) — or, with `separate_points=True`, decomposes them in a task-only call without seeing
  candidates (or locks `Query.points` when already supplied) so candidates cannot anchor the
  points — and attaches each kept unit to the point it argues at; a unit it attaches to none,
  that only repeats the choice any competent answer would make, or that only offers a narrow
  single-paper variant without clear marginal value is not supplied ("named no
  decision point"). A unit brought in by `requires` argues at its head's point.
  `Selection.points` carries the list on. **A failed judge supplies nothing**, preventing
  unverified fallback reuse.

### 3. Adaptation

`Adapter.adapt(selection, query, context) -> SituatedGuidance` prepares selected experience for
the executor:

- **Item-level adapters (`DirectUse`, `ContextualGrounding`, `GuidanceSpecialization`,
  `ProceduralReconfiguration`, `FeedbackRevision`).** `DirectUse` is the default, with or
  without an LLM: it supplies the selected units as stored (or as the judge restated them) under
  the request's decision points. Every LLM item rewrite (including the `Judge`'s) is restricted
  to three safe edits: drop irrelevant clauses, bind abstract references to entities already in
  the request, and reorder — never inventing tools, commands, numbers, or claims, and discarding
  (rather than truncating) any rewrite that exceeds `max_chars` (an item adapter then keeps the
  stored text; the judge drops the unit). `revise()` re-adapts upon mid-episode feedback up to
  `max_revisions`.
- **No plan synthesis.** An adapter that synthesized a plan around the selected units
  (`StrategySynthesis`) was removed: its plan set the answer's coverage by what the units touch
  (section 1), and in the web UI its numbered steps, aligned one to one with the decision points,
  became the answer's outline. A settings file that still names `strategy_synthesis` opens with
  `direct`. Explicit requests for that adapter through the CLI or API fail validation.

### 4. Application

`SituatedGuidance` renders a prompt block without internal unit IDs. With decision points (the
query's, section 1) it opens with them as an unnumbered, non-exhaustive coverage checklist of
questions a complete answer settles, and labels each item with the question it bears on
(`Bears on:`, from `GuidanceItem.point`), keeping item order and numbering and framing
single-paper findings as situational caveats or conditional alternatives rather than replacements
for mainstream baselines. The points check coverage. Both web prompts respect the user's requested
structure and headings and avoid copying the checklist's labels and numbering. The guidance
surfaces unresolved conditions as explicit checks, states `evidence_basis` when scope limits
transfer (preserving
`Applies when` on document-derived units even after judge restatement, while keeping paper
titles in `GuidanceItem.origin_title` out of the prompt so agents verify applicability rather
than name-dropping citations), and exposes `render_reminders()` for KV-cache-friendly prompt
tails. After execution, `record_outcome()` logs applied units and episode outcome.

## 8. Maintenance

`agentexp.maintenance` governs repository evolution through four operations:

| Operation | Trigger | Effect |
|---|---|---|
| **Admission** | newly formed or imported candidates | accept (`admitted`), defer (`deferred`), reject (`rejected`), or absorb a duplicate of an admitted unit (its evidence moves to that unit; it is set `rejected` with a `merged_into` edge) |
| **Consolidation** | redundant or fragmented admitted units | merge near-duplicates with the same conditions (`merged_into`; units whose conditions differ are kept apart); nominate or jointly distill connected regions; abstract related units into the next level |
| **Refinement** | contradicting execution evidence | narrow `conditions` or revise `guidance` as a new version |
| **Retirement** | low reliability, negative/zero net gain, or invalidated evidence | downweight in ranking, soft-retire (`retired`, restorable via `restore()`), or explicitly `purge()` |

### Verification levels

Every maintenance transition records the `check_level` that justified it:

- **`support`** — static structural and evidential verification against cited source spans
  (plus optional `judge_support` LLM verification; fast, no agent execution);
- **`paired`** — interventional A/B execution on tasks with vs. without the unit via a `Runner`
  (`check_repeats` runs per arm, skipping tasks where selection would not supply the unit; passes
  when the lower confidence bound at `confidence_z` exceeds `min_gain`, rejects when the upper
  bound falls short, and defers otherwise);
- **`collection`** — joint evaluation of replacement units alongside the active repository.

### Relation linking, refinement, and pairwise consolidation

- **Admission-time relation linking.** Deterministically links complementary conditional branches
  sharing a trigger or symptom as `variant_of` (`link_variants`). With `judge_relations=True`
  (`agentexp maintain --relate`), an LLM inspects hybrid RRF neighbors of newly admitted units
  to add `requires`, `conflicts_with`, `alternative_to`, `specializes`, and `variant_of` edges
  marked `llm_judged`.
- **Guarded refinement.** Triggered by failed episodes citing an applied unit. A proposed
  revision (to a lesson, procedure, or precedent summary) is committed only if it materially
  updates `guidance` or `conditions`, passes `support` checks, and (with a `Runner`) does not
  regress on the failed task, `paired_tasks`, or prior supporting tasks; otherwise the unit is
  kept unchanged and flagged `review:revision_rejected`.
- **Pairwise consolidation and project scope.** Re-verifies guidance similarity and
  negation-aware condition compatibility before absorbing duplicates, preserving document and
  authored provenance (`origin`, `source`, `source_time`, `domain`, `"not yet observed"` notes)
  without miscounting static passages as execution runs. Merging units across different projects
  promotes the survivor to general experience (`project=None`); `set_project()` rescopes
  explicitly, and deleting a project promotes its units to general.

### Region-level consolidation

When guidance fragments across connected units of a task family (`similar_to`, `variant_of`,
`specializes`, `part_of`) or accumulates repeated refinements, `nominate_regions` flags candidate
subgraphs (`review:region:<id>`). `consolidate_region()` (or a sweep with
`consolidate_regions=True`, LLM, and `Runner`) accepts a joint replacement only when:

1. every original condition's fate (`preserved`, `changed`, `omitted`) is explicitly accounted
   for and verified against the replacement units (omitting an `essential` condition requires
   justification);
2. every original unit's guidance and evidence maps to a replacement unit (`derived=True`,
   `lineage` populated), preserving `protect_authored` and keeping procedures procedural;
3. replacement units pass candidate/support checks without length bloat, cover every historical
   consultation query where originals were supplied (up to `region_max_tasks`), and do not
   regress at `collection` check level.

Committed regions retire originals with `consolidated_into:<id>`, link `specializes` and
`supersedes` edges, and can be reverted atomically via `rollback_region(id)`.

### Level abstraction

Experience has an abstraction `level`. Units formed from trajectories, read from documents, or
imported are level 1 (a pack keeps the levels it records). A level n+1 unit is distilled from
two or more level n units and states the pattern they share; level n+1 is only ever abstracted
from level n. Unlike a region replacement, abstraction rewrites nothing: the members stay
admitted and each `specializes` the new unit (`check = declared`), so the library holds a
hierarchy whose every level can be retrieved. Level does not change ranking.

`abstract(level, unit_ids?)` (CLI `agentexp abstract --level n`), or a sweep with
`abstract_levels=True` and a model (levels 1 up to `abstract_max_level`), takes connected groups
(`similar_to`, `variant_of`, `alternative_to`, `part_of`, across task families) of at least
`abstract_min_units` admitted level n units without an active level n+1 parent. The model
proposes abstractions of subsets; one is kept only when:

1. it has at least two members, all from the group, each with a stated instantiation;
2. it passes the candidate checks, citing the members' supporting evidence as `derived=True`
   (with an `analysis` of why the pattern holds);
3. its guidance is no longer than its members' together and is not a near-duplicate of any one
   member (directive or full guidance).

The kept unit (`formed_by = abstraction`, `level = n+1`, project and task family kept only when
all members share them) enters as a candidate with an `abstract` history record and goes
through admission. Duplicate absorption, pairwise merging, and regions consider units of one
level only, so an abstraction is never absorbed into its members; a duplicate of an admitted
level n+1 unit is absorbed into it instead, and the members specialize that unit. Retiring an
abstraction leaves its members untouched and free to be abstracted again.

### Source corrections, scheduling, and three-tier retirement

- **Source invalidation and relabeling.** `invalidate(trajectory_id)` withdraws a poisoned or
  retracted source record, retiring units left without support and flagging lineage dependents.
  `relabel(trajectory_id, outcome)` propagates audited outcome corrections across consultations
  and reliability counts.
- **Scheduling.** `maintain()` processes new candidates and failure refinements on every call,
  and runs full repository sweeps (`sweep=True` standalone; every `sweep_every` episodes in
  closed-loop harnesses) to reconsider deferred units, consolidate, and retire.
- **Three-tier retirement (never on disuse alone).** Because an unused unit may simply be
  `unreachable` through current index keys (diagnosed in section 12), retirement requires
  low reliability or statistically bounded non-positive `utility_gain`:
  1. *Downweighting:* sweeps cache per-unit observed gain for ranking, while periodic exploration
     (`explore_every`, logged as `explored`) prevents irreversible starvation.
  2. *Archiving (`retired`):* removes index keys while preserving history. `protect_coverage`
     holds gain-based retirement (flagging instead) when an admitted unit `requires` the target
     (`review:required_by_admitted`) or it is the sole recovery for an error symptom
     (`review:sole_recovery`). `restore(unit_id)` re-runs admission checks on archived units.
  3. *Deletion (`purge`):* irreversible erasure of retired/rejected payloads, history, keys, and
     adapted usage snippets, leaving only a tombstone; refused if active units depend on it.

## 9. Integrations

- **Python facade & harness** — `ExperienceLibrary`, `ExperienceHarness` (`HarnessSession`), and
  `ReActAgent` (`agentexp.integrations.harness`) wrap multi-step tool agents with automatic
  trigger gates, KV-cache-safe reminder tails, objective verifiers, and behavioral attribution
  (`infer_applied_units`, in `agentexp.integrations.attribution`).
- **MCP server** — `agentexp mcp --db exp.db` exposes `exp_consult`, `exp_record_trajectory`,
  `exp_feedback`, `exp_propose`, `exp_show`, and (with an LLM) `exp_revise`, supporting
  asynchronous `--background` formation/maintenance, `--judge`, and `--min-relevance`.
- **Claude Code lifecycle hooks** — `agentexp hook` and `agentexp hooks-config`
  (`agentexp.integrations.claude_hooks`) bridge `UserPromptSubmit`, `PreToolUse`, `PostToolUse`,
  `PostToolUseFailure`, and `Stop` across short-lived subprocesses, auto-matching `cwd` to
  `Project.path` and spawning detached learning on session stop.
- **Antigravity lifecycle hooks** — `agentexp agy-hook` and `agentexp agy-hooks-config`
  (`agentexp.integrations.antigravity_hooks`) bridge Antigravity's camelCase `hooks.json` events
  (`PreInvocation`, `PreToolUse`, `PostToolUse`, `Stop`), injecting guidance via `injectSteps` and
  parsing ground-truth turns from `transcriptPath` (`transcript.jsonl`) for detached background
  learning on `Stop`.
- **Web UI** — `agentexp ui` (`agentexp.web`, extra `agentexp[ui]`) is a leaf layer over the
  library: nothing outside `agentexp.web` imports it except the `ui` command, which does so
  lazily, so the library and every other command work without FastAPI or uvicorn installed
  (`tests/test_ui_boundary.py`). What the CLI and the UI share lives in the library:
  `agentexp.settings` (`settings.yaml`, `.env` keys, building the model, search, and library a
  setup names) and `agentexp.agent` (`AnswerAgent`, the single-turn answer agent and judges).
  `agentexp.web` keeps only the app, its routes, the serving `Runtime`, and the static page.
- **Out of scope** — parameter-level experience internalization (survey section 5.5).
- **Planned (v0.2)** — OpenAI Agents SDK, LangGraph, and exporting procedures as Agent Skills.

## 10. LLM, embedding, and search providers

`LLM` and `Embedder` are minimal protocols implemented by `AnthropicLLM`, `OpenAICompatLLM`,
`DeepSeekLLM`, `GLMCodingPlanLLM`, `OpenAICompatEmbedder`, `AliyunEmbedder`, `ZhipuEmbedder`,
`SentenceTransformerEmbedder` (optional extra), plus the deterministic `ScriptedLLM` shipped for
tests (`FakeEmbedder`, its embedding counterpart, lives in `tests/helpers.py`). Library mode defaults to offline `"bm25"`; CLI and web
UI default to `auto` (section 6). Optional `WebSearch` (`TavilySearch`) lives outside the
experience lifecycle (section 14).

## 11. Cost accounting

Experience benefits must be evaluated net of acquisition, consultation, and maintenance cost.
`Cost` (`agentexp.cost`) meters LLM calls (`input_tokens`, `output_tokens`,
`cached_input_tokens`, and `unmetered_calls` when a provider omits usage), embedding calls and
texts, check-runner agent episodes, web searches, and wall time across nested `meter()` scopes.
Open scopes live in a `ContextVar`: a worker thread reports into the caller's scopes only when it
runs in a copy of the caller's context (`contextvars.copy_context().run`), and a scope is safe
to add to from several threads. Failed provider calls, completions and embeddings alike, raise
`LLMError`.

Each consultation records its cost on `UsageEvent`; `form()`, `maintain()`, `invalidate()`, and
`relabel()` attach metered cost to their return plans. `ExperienceLibrary.costs()` aggregates
cumulative spending across four buckets — `consultation`, `formation`, `maintenance`, and
`evaluation` — surfaced in `agentexp stats` and the web UI.

## 12. Evaluation

`agentexp.evaluation` implements survey section 7, separating intrinsic repository quality from
controlled downstream improvement claims.

### Intrinsic quality assessment and atomicity

`ExperienceLibrary.assess()` (`agentexp assess`, `POST /api/assess`; `evaluation/quality.py`)
reports three complementary readings side by side without collapsing them into a single composite
score:

- **Reference audit (`intrinsic.py`)** — evaluates the seven survey §7.2 dimensions strictly
  against an independent `QualityReference` declared beforehand; dimensions lacking a reference
  are explicitly reported as unaudited. Coherence is the exception: asked for without declared
  groups, it audits groups found in the library itself (`candidate_groups`).
- **Evidence-grounded review (`review.py`)** — scores each unit 1–5 against its cited source
  spans on `evidential_support` ($e$), `actionability` ($g$), `applicability` ($c$),
  `reasoning`, and `generality` with concrete revision feedback. Reviews are stored separately
  in `reviews` keyed by `ExperienceUnit.content_hash()` (covering `goal`, `guidance`, and
  `conditions`), remaining valid across status or scope updates until content changes.
- **Structural diagnostics (`diagnostics.py`)** — deterministic checks flagging overly `long`
  units, source-`bound` copy-paste leakage, `goal_leak` (goals that encode a proposed solution,
  winning option, or exact parameter instead of the functional objective or decision point), and
  `unreachable` units over a representative query set.

In addition, **`AtomicityEvaluator` (`atomicity.py`)** performs blind standalone readability
audits (presenting a unit *without* its source document or trajectory) to catch dangling
references (*"this method"*, *"Table 2"*), undefined paper-coined symbols, or caveats orphaned
from an unexplained parent method. It runs on demand (it is not part of `assess()`), and its
results are not stored.

`evaluation/issues.py` (`find_issues`, `health()`) compiles low review scores, structural
diagnostics, unreviewed failed applications, low reliability, and `review:*` flags into a
severity-ordered maintenance worklist without mutating units.

### Downstream comparison protocols

The protocols that run an agent (`compare_access`, `stream_comparison`, `checkpoint_audit`) run
it as `EvalAgent(task, library | None) -> Trajectory` on isolated `ExperienceLibrary.fork()`
copies, so experimental arms share an identical starting state and audit runs never leak back
into the library under test. `utilization_report` reads stored usage events, `replay` drives the
maintenance `Runner`, and `mechanism_contrast` analyses a finished checkpoint audit:

| Protocol | Survey § | Claim | Reports |
|---|---|---|---|
| `utilization_report` | 7.3.1 | diagnostic | gate counts, retrieved/selected/supplied/applied funnel, pool vs. delivery recall, cost |
| `replay` | 7.3.3 | diagnostic | single-decision counterfactuals: original unit vs. none vs. verified replacement vs. length-matched irrelevant unit |
| `compare_access` | 7.4.1–7.4.2 | fixed experience reuse | paired difference + SE, solved-by-both/only-with/only-without/neither transitions (`Transitions`), matched control budget (`baseline_attempts`), preparation cost amortization |
| `stream_comparison` | 7.5.2 | sustained improvement (observational) | updating vs. frozen repository across task windows, family regressions, cost |
| `checkpoint_audit` | 7.5.1 | sustained improvement (interventional) | shared-start configurations audited on held-out checkpoints with updates frozen |
| `mechanism_contrast` | 7.5.4 | learning mechanism improvement | difference-in-differences, area under checkpoint curve per unit cost, spec diff, and mechanism provenance verification |

## 13. Learning mechanism versions

To test whether a revision improved *how the system learns* rather than merely accumulating more
units (survey sections 2.5, 7.5), `agentexp.mechanism` makes the learning mechanism a versioned,
hash-addressable specification:

- **Spec and hash (`mechanism_spec`, `mechanism_id`).** Captures formers (classes, parameters,
  and prompt/module source hashes), maintenance policy, adapter, retrieval/selection/judge
  configuration, embedder, LLM identifier, language, runner presence, `sweep_every`, and
  lifecycle package hashes — excluding credentials and transient runtime state.
- **Registry and provenance.** Opening a library registers the active mechanism (`mechanism:<id>`)
  with its parent link (read-only/import commands pass `register_mechanism=False`).
  `revise_mechanism(Provenance(...), **overrides)` and `fork(..., provenance=...)` record
  whether a change came from a `human`, `optimizer`, or `agent` and which trajectories informed
  it; only `agent`-authored revisions support self-improving mechanism claims.
- **Stamps.** Locally formed units, history records, reviews, and usage events stamp the active
  `mechanism_id` for audit in `mechanism_contrast`.

## 14. External knowledge: web search

Experience captures reusable guidance distilled from prior trajectories; web search retrieves
live external facts. `agentexp.search` keeps the two strictly separate:

- **Protocol and metering.** `WebSearch` (`TavilySearch` via `TAVILY_API_KEY`) runs through
  `search.web_search`, metering `search_calls` and `search_seconds` in `Cost` and raising
  key-redacted `SearchError` on failure.
- **Non-experience boundary.** Search snippets render in a separate prompt block
  (`render_sources`) marked external and untrusted; they never enter `units`, `keys`,
  `relations`, or `usage` automatically.
- **Controlled A/B sessions.** In the web UI, each comparison turn executes one shared search
  (`search_query`, $\le 400$ chars) and evaluates **web search only** against **experience + web
  search** over identical snippets, isolating how experience alters reasoning and decisions when
  *Learn* forms contrastive trajectories from judged turns.

## 15. Multiple experience libraries

A workspace may manage multiple physical SQLite libraries (`agentexp.multi.LibraryManager`,
configured via `libraries` + `default_library` in `settings.yaml`). Whereas `Project` applies
soft ranking preferences within one store, multiple libraries enforce hard physical isolation:

- **Federated consultation.** Queries each selected library's `Retriever` with its own index and
  embedder, normalizes reciprocal-rank scores by each library's top match weighted by relative
  peak `relevance` (so an irrelevant library cannot interleave noise into the pool), and runs a
  single unified `Selector` over `FederatedStoreView`, then the primary library's `Adapter`.
  With one library selected, consultation goes straight to that library.
- **Per-library attribution.** Writes isolated `UsageEvent` records and routes
  `record_outcome_multi` updates back only to the owning libraries, preserving invariant 3.
- **Targeted acquisition and maintenance.** Every acquisition flow in the web UI (session
  *Learn*, document learning, batch directory ingestion, skill and trajectory import) targets a
  chosen library or creates and registers a new one inline; pack import is CLI-only
  (`agentexp import-pack --db`), into the library file named. Maintenance runs strictly within a
  single library's boundary.
