# `agentexp.utilization`

`Utilize(R_k, q_k, h_{k,<=t}) -> A_{k,t}`: decide when to consult experience, what to supply,
and in what words, for one decision of a running agent. Spec: [design.md §7](../../../docs/design.md#7-utilization).

The output is `SituatedGuidance`, possibly empty. Utilization never writes a unit
(invariant 3): an in-episode correction becomes experience only through formation and
maintenance.

## Pipeline

| Step | Module | What it does |
|---|---|---|
| Triggering | `triggers.py` | When to consult. `default_trigger()` is `AnyTrigger` of `TaskStartTrigger`, `ErrorTrigger`, `LoopTrigger`, `BeforeIrreversibleTrigger`, and `ManualTrigger`. |
| Retrieval | `retrieval.py` | `Retriever` builds a candidate pool: field-routed BM25 (FTS5) over index keys (`symptom` boosted on error queries, `goal`/`guidance`/`condition` prioritized over raw source `task`), plus vector matching when an embedder is set, fused by reciprocal rank, then expanded along `fixed_by`, `requires`, `implemented_by`, `alternative_to`. A high rank reflects only the matcher. |
| Selection | `selection.py` | `Selector` checks applicability against `Context`, ranks, builds the set, and stops at the delivery budget. Optional `Judge` (`judge.py`) decides fit in one model call. |
| Adaptation | `adaptation.py` | `Adapter`s turn the selected set into `SituatedGuidance`: `DirectUse` (default, with or without an LLM: supplied under the request's decision points), `ContextualGrounding`, `GuidanceSpecialization`, `ProceduralReconfiguration`, `FeedbackRevision` (`adapter_from_name` resolves built-ins by name). |
| Usage | `usage.py` | Utility from usage events: `utility()` (success rate when applied) and `utility_gain()` (stratified by `(task_family, error_triggered)`, and restricted to retrieved/considered counterfactuals when `task_family` is unset). |

`context.py` holds `Context` (facts conditions are checked against; `None` means unknown, so
the condition stays open) and `Query` (the retrieval request; observed symptoms stay observed).

## Retrieval foci

- **Step focus.** With a subgoal, symptoms, `next_action`, or a request for help, the focus
  decides and the task counts at `context_weight` (0.5), so steps of one episode do not all
  receive the same units.
- **Decision points.** `Query.points` names the decisions a task turns on, known before acting
  (`ExperienceLibrary.consult_inspected(points=...)`; the web UI's staged mode draws them from
  `AnswerAgent.analyze`). Each point is searched on its own, and a unit counts by the point it
  matches best, not the sum over points, so a unit touching several points weakly does not push
  out the one answering a point. The task keeps its full weight beside them, so an analysis
  that misses a situation the task names loses nothing the task alone finds. The points share
  one selection, budget, judge call, and usage event.
  The points are an estimate of the task's decision points (design.md section 1: decision
  point → options → choice → argument). An answer's coverage is the points at which it makes a
  choice; a unit is an argument at one point and can deepen a choice, add a missed point, or,
  by drawing the answer's allocation toward its own points, crowd other points out.

## Selection

- **Applicability.** `ApplicabilityChecker` checks keyed conditions against the `Context`. A
  violated required condition excludes the unit; unkeyed or unknown conditions travel on as
  open checks for the agent.
- **Ranking.** `weights=(0.6, 0.2, 0.2)` over relevance, reliability, and observed gain (the
  executor's own once it rests on enough episodes), plus `recency_weight` (0.01) times the
  unit's place in the candidates' time range (`source_time` if learned from a published
  source, else `created_at`; compared by day), so among otherwise equal units the newer
  ranks first; exact ties go to the newer unit. `scope_weights` ranks the request's project
  first, then general units, then other projects' (applied once, without compounding
  retrieval's pool ordering); scope never excludes. When a `Precedent` is selected, key steps
  from its cited `step_span` are expanded (condensing back to `summary` when tight on budget).
  `min_relevance` drops weak matches (off by default). Every `explore_every`-th consultation
  ranks without the gain term, so disuse caused by downweighting is not taken as evidence.
- **Set construction.** Drops near-duplicates, all but one unit per source document (`doc:`), and one of two `alternative_to` units, flags
  `conflicts_with`, and supplies a unit only together with the units it `requires`.
- **Budget.** At most `max_units` units (5) and `max_chars` characters (4000).
- **Decision guide.** The first `decision_guide_units` supplied units, in rank order (1 by
  default; `None` for all), carry their decision guide ("How to decide"); the rest are
  delivered *condensed*, with directive and analysis but without the decision guide. A unit that
  does not fit the budget in full is condensed before it is skipped, so a shorter,
  lower-ranked unit never takes the room of a higher one. `deliver_decision_guide=False` leaves
  the decision guide out of every unit. The stored unit always keeps it. See design.md §7 and
  `experiments/reasoning`, `experiments/openended` for the measurements behind the default.

Condensed or adapted items are marked on `GuidanceItem` (`condensed`, `adapted`), and the text
the agent read is recorded on the usage event (`supplied_text`).

```python
lib = ExperienceLibrary.open(
    "exp.db",
    selector_options={"max_units": 8, "max_chars": 6000, "decision_guide_units": 2},
)
```

## Judge

The web UI enables judged selection by default. With the default `direct` adapter it uses
`Judge(llm, adapt=False)`. The selector offers up to 10 candidates after filtering and
deduplication, and delivers at most 4 units including prerequisites. Explicit settings for
`selection.max_candidates` and `selection.max_units` override these defaults. The retrieval
pool can be larger than the judge's shortlist.

In this mode the judge sees a short excerpt of the directive, its goal, evidence type,
applicability and all condition checks. Supplied decision points are locked. The judge
returns candidate references and point numbers and can decline all candidates. Without
a plan it can also list decision points. Only the judge sees the excerpt. Delivery uses
the stored text with the normal decision guide and character budgets described above.

For calls that ask the judge to rewrite guidance, the Python API default
`Judge(llm, limit=..., max_chars=800)` reads the pooled candidates (with full decision
guide preserved until after the judge chooses) against the request, checks each candidate's
target `goal` and conditions, keeps those whose goal aligns and conditions hold (possibly none),
keeps the set free of contradictions, and restates each one.
Each candidate shows its basis (`evidence_basis`); one paper's findings are kept only when the
request is in that paper's setting, and restating never moves a unit to another goal or subject.
A rewrite may only remove, bind to entities the request names, and reorder; an over-long
rewrite is discarded, not truncated. A failed or malformed call supplies nothing. Kept units
then meet the delivery budget each together with what it `requires`: both enter or neither.

In the same call (`points=True`, the default) the judge lists the request's decision points,
at most `max_points` (6), each a question without its choice. The query's own points take
the first slots, and the judge's item numbers are mapped to the retained points, even when the
judge lists them in a different order. With `separate_points=True`, the judge first decomposes
the request's core decision points without seeing any candidates (or reuses `Query.points` when
already supplied) and locks that list for candidate selection so candidates cannot anchor the
decision points. It also avoids selecting redundant candidates that make the same core claim at
the same decision point, preferring fewer items over padding to `limit`. Once points are listed,
a unit attached to none is not supplied ("named no decision point"); an over-long point is
dropped, not cut; a unit brought in by `requires` argues at its head's point. The list travels
as `Selection.points`, the attachment as `Selected.point` / `GuidanceItem.point`. Without a
judge, `Selection.points` is the query's own. `SituatedGuidance.points`, the list that leads the
answer's coverage, is `Selection.points` only when the query brought points: a list the judge
drew up alone, with the candidates in view, leans toward their topics and is used for attachment
only.

## Rendering

`SituatedGuidance.render()` is the block placed ahead of the work: the request's decision
points first when there are any, as an unnumbered, non-exhaustive checklist of questions a
complete answer settles (so they, not the supplied units, lead coverage, without reading as an
outline to copy), then the numbered experience items (framing single-paper findings as
situational caveats or conditional alternatives rather than replacements for mainstream
baselines), each with `Bears on: <question>` when attached; `render_reminders()` is the short
tail appended to every later request. Rendered text omits unit ids and paper titles; an item
read from a paper says so as its `Basis` (one study's findings in its own setting, and whether
observed in execution) and keeps its `Applies when` even after the judge restated it; the title
stays on `GuidanceItem.origin_title` for display.

## Tests

`tests/test_utilization.py` and `tests/test_usage.py`; offline, with `ScriptedLLM` for the judge
and LLM adapters.
