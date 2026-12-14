# `agentexp.organization`

Index keys and typed relations over **one** typed property graph. Spec:
[design.md §5](../../../docs/design.md#5-organization-one-typed-property-graph).

Experience, trajectory and decision point nodes share one graph.
Index keys belong to units or decision points.
The survey's flat, tree, graph, and hierarchical-graph patterns are
retrieval strategies over this one graph (see `utilization/retrieval.py`), not separate
stores. Relation types are grouped in design.md §5: layered (`derived_from`,
`implemented_by`), record graph (`fixed_by`, `contradicts`, `similar_to`), content tree
(`part_of`, `specializes`, `variant_of`), skill graph (`requires`, `alternative_to`,
`conflicts_with`, `followed_by`), and maintenance lineage (`merged_into`, `supersedes`).

## Index keys (`keys.py`)

A unit filed only under the task it was learned in is missed by a new task with the same
problem under another description, so `index_keys(store, embedder, unit)` keys each unit
several ways:

- its target `goal` (`kind="goal"`, exclusively for the unit's abstracted objective);
- its guidance text;
- its applicability conditions;
- the source tasks behind its evidence (`kind="task"`: compacted via `compact_task_key` when a source prompt exceeds 240 characters or contains code fences, or cited passage sections when learned from a document);
- the symptoms (normalized error signatures) observable before the remedy is known.

Without an embedder (`"bm25"`, a library's default) keys carry no vectors and are matched by BM25
only. `index_unit(store, embedder, unit)` computes and stores the keys.

A unit learned from a document is keyed by the sections of the passages it cites, not by the
reading trajectory's task (`Read: <title>`), which every unit from that document shares. A
unit's decision guide (`How to decide`) and exclusion conditions are delivered but never keyed.

## Applicability and retrieval

`Conditions.facets()` separates positive task descriptions, runtime requirements,
exclusions and document evidence background. The default condition key contains
the task followed by positive runtime hints. The original items still drive the
applicability checker. The original evidence background remains available for
assessing transfer. The library stores one condition vector per unit.

```sh
agentexp structure-conditions --db exp.db --limit 144 --dry-run
agentexp structure-conditions --db exp.db --limit 144 --apply
agentexp structure-conditions --db exp.db --extract --unit-id exp_a --apply
```

The default path refreshes stale condition keys on admitted lessons and procedures.
Newly indexed units use this representation automatically. Preview does no writes
to units or keys. Applying uses the library's embedder when present.
`--extract` calls the configured LLM even for a preview. It builds a compact
profile with subject, operation and qualifiers from the positive task text only.
The profile replaces the regular condition key, leaves review hashes unchanged
and is ignored on reindex if its source text has changed. Current profiles are
skipped unless `--overwrite` is requested. Use `--overwrite` without `--extract`
to switch back to the regular representation. The equivalent Python API is
`lib.structure_conditions(unit_ids=ids, dry_run=False)`.

The retriever reranks a shortlist after reciprocal rank fusion and before the
pool cutoff. With the default pool of 20 and inspection budget of 40 it considers
30 direct matches, leaving capacity for graph expansion. It scores the best
weighted query part against each member's condition, combining 70% nonnegative
cosine similarity with 30% query-term coverage. Without vectors it uses coverage.
The fused score is multiplied by `1 + condition_weight * condition_fit`. This
reuses the query embeddings. Set `retriever_options={"condition_weight": 0}`
on the library to disable reranking. Hard context checks remain in selection.

## Cross-unit goal normalization (`normalization.py`)

### Independent member intents

The optional independent path builds each member's search representation before
grouping. Use an existing copy with its original embedding model. The preview
calls the configured language model for missing, legacy or stale intents.

```sh
agentexp prepare-intents --db exp.db --limit 200 --dry-run
agentexp prepare-intents --db exp.db --apply
agentexp normalize-goals --db exp.db --independent --contextual --neighbors 20 --apply
agentexp search "chart export" --db exp.db --independent --node-weight 0.10
agentexp search "chart export" --db exp.db --independent --node-weight 0.20 --rerank-weight 0.50
agentexp search "chart export" --db exp.db --nodes
```

Independent normalization also prepares missing intents if the separate
preparation step is omitted. Use the same flag on subsequent normalization
runs. Migrate legacy aliases separately before using this path. A prepared
v2 intent identifies the task subject, operation and decision variable from
the member title and positive task context. The model is asked to omit answers
and leave incidental qualifiers in the condition field. Chinese operations
are rendered as a question. Legacy v1 text stays unchanged until an explicit
preparation or independent normalization updates the profile. Changes to these
inputs invalidate the projection. Run preparation again after editing them or
adding members. Incremental runs skip current inputs. Reindexing embeds
existing profiles again without another extraction. Only prepared units are
eligible for independent task retrieval. Legacy retrieval remains available.

Optional listwise reranking sends the query and excerpts of up to 30 eligible
members (title, positive situation, guidance) to the configured model. Supply
`--llm` to select it explicitly. A positive `--rerank-weight` blends its
ordering with retrieval ranks. Zero, the default, skips this call. In Python
pass `DecisionReranker(llm, weight=0.5)` from `agentexp.utilization.reranking`
as the `reranker` option alongside `independent=True`. Incomplete or invalid
permutations and provider errors preserve the original ranking.

To supplement the first 30 vector results with up to 18 additional guidance
matches, add `--guided-recall`. With a positive rerank weight this also
enables compact reranking. Use `--compact-rerank` alone with a positive
weight to keep the original shortlist size. Compact mode sends only the query,
titles and brief positive situations, asks for an ordered prefix of up to
18 references, and appends remaining candidates in their initial order.

```sh
agentexp search "chart export" --db exp.db --independent --node-weight 0.2 --guided-recall --rerank-weight 0.75
```

The Python equivalent sets `guided_recall=True` and uses
`DecisionReranker(llm, weight=0.75, compact=True)` in the independent
retriever options. Additional vector memory is roughly four bytes per
embedding dimension per member. The original search modes remain available.

To compare the guidance behind competing candidates, pass
`--review-weight 0.15` alongside a positive `--rerank-weight` and either
`--guided-recall` or `--compact-rerank`. This opt-in step makes a second
model call with the query and up to 28 titles, situations and guidance
excerpts. It can increase latency. A missing or invalid second ballot keeps
the first ranking. In Python use
`DecisionReranker(llm, compact=True, weight=0.75, review_weight=0.15)`.
No offline review or member record is changed.

Use `--cross-recall` with `--independent` to keep the guided shortlist
and include up to 12 more experiences from distinct decision points absent
from the first 48. This uses the prepared vectors and enables guided recall.
Distinctive words and Chinese character pairs shared with the applicability
text (`conditions.when`) help select these extra candidates. Cosine similarity
to the combined member vector can also surface paraphrases. The blended
ranking limits lexical penalties for the model's first ten matches. The in-memory
lookup is built on first use. No database rebuild is needed.
With a positive review weight, `--review-on-demand` restricts second calls
to queries where the two top tens share at most four hits and the blended
scores at positions ten and eleven differ by at most 0.6% of the initial peak.
The two options can be enabled separately.

```sh
agentexp search "chart export" --db exp.db --independent --node-weight 0.2 --cross-recall --rerank-weight 0.75 --review-weight 0.15 --review-on-demand --limit 20
```

Add `--rewrite-query` to try technical and situational paraphrases when
the original and reranked lists disagree. This opt-in path screens up
to five additional members and compares their guidance with existing
matches. The first nine stay in place. When the gate stays closed, it
adds no calls. Rewriting and guidance comparison can add two model
calls and one embedding batch. If rank ten is uncertain, up to two
new matches compete with it directly. A win must hold in both
presentation orders. This can add up to four more model calls.
In Python pass `rewriter=QueryRewriter(llm)` from
`agentexp.utilization.rewriting`. Use `on_demand=False` on the rewriter
to reproduce the previous always-on strategy, `focused=True`
(`--focused-rewrite` in place of `--rewrite-query`) to try verbatim
decision and constraint extraction with direct applicability screening,
or `pairwise=False`
to keep on-demand rewriting without pairwise review.

Use `--supplement-rewrite` or `QueryRewriter(llm, supplement=True)` to
retain the original rewrite matches and add a second shortlist of up to
five grounded matches. The original shortlist has first use of the search
budget. Shared results count once. The combined mode keeps the first nine
results and allows at most two pairwise challenges across both lists.
It can add another rewrite, embedding batch and guidance comparison.

In Python set `cross_recall=True` on the independent retriever and
`on_demand=True` on the compact reranker above. Omit both review options
for a single ranking call.

In Python use `lib.prepare_intents(dry_run=False)` and
`lib.normalize_goals(independent=True, contextual=True, neighbors=20, dry_run=False)`.
`lib.rename_decision_point(point_id, goal, description=...)` keeps the node ID and
increments its version. `lib.assign_decision_point(unit_id, goal)` moves a prepared
unit to a scoped existing or new point. Assigning several units to a common name
merges their memberships. Giving a subset a new name splits them. Wrap related
moves in `lib.store.transaction()` when they should commit together.

### Shared-label workflow

After formation or `backfill-goal`, optionally run a separate comparison pass.

```sh
agentexp normalize-goals --db exp.db --limit 144 --dry-run
agentexp normalize-goals --db exp.db --contextual --neighbors 20 --dry-run
agentexp normalize-goals --db exp.db --unit-id exp_a --unit-id exp_b --apply
agentexp normalize-goals --db exp.db --migrate-aliases-only --dry-run
agentexp decision-points --db exp.db --unit-id exp_a
agentexp search "chart format" --db exp.db --nodes
agentexp search "chart format" --db exp.db --decision-fusion
```

Use the configured model and the library's vector embedder, or supply `--llm` and
`--embedder`. Both modes call the model. The default preview returns proposed groups,
their current labels, `proposed_updates` and cost. Applying recomputes the plan, so
model responses can differ. Python callers use `lib.normalize_goals(dry_run=False)`
to apply. Neither mode runs automatically during ingestion or retrieval.

Use `lib.search_decision_points(text)` for direct node hits with cosine scores.
For experience search, passing `retriever_options={"decision_fusion": True}`
to `ExperienceLibrary.open` enables the SQLite three-field index. It combines
the member's own guidance and applicability with the node goal before cutting
the candidate list. Local goals also work before normalization. Task queries
use lexical backfill when vector results are sparse. Symptom and step queries
keep their existing routing.

Only admitted semantic and procedural units with a goal are eligible. Repeated
`--unit-id` options define the entire comparison set. A limit takes the first eligible
units in selection order. Without either option the pass considers the whole library.
Within each project and granularity, identical labels share a representative.
The union of cosine neighbor lists (defaults of 4 neighbors and 0.55 minimum
similarity) supplies candidates. A group requires a positive model judgment for
every pair of distinct labels. Existing shared or previously normalized labels
stay fixed, and two such groups cannot be joined.

For large collections, `--contextual` (Python `contextual=True`) adds a second
neighbor list ranked by 55% goal and 45% applicability cosine. The minimum
goal similarity applies to both lists. The planner keeps high-confidence pairs
(goal at least 0.83 or 70/30 goal/context score at least 0.76) and reciprocal
top-three alternatives with a joint score of at least 0.70 and context score
of at least 0.63. This second path excludes pairs known to share a source.
Sources never enter model prompts. The thresholds are calibrated for the ACL
experiment and may need adjustment for different embedding models.

One additional round proposes up to two missing comparisons among the eight
strongest confirmed neighbors of each goal, subject to the goal floor and
a joint score of at least 0.64. An explicit rejection is never retried.
`candidate_pairs` includes this round and `completion_pairs` reports its size.
Each common confirmed neighbor adds 0.025 to merge priority, capped at three
neighbors. Every cross-group pair still needs a positive judgment. If a proposed
name collides, the planner can use the next most supported approved name.
Preview the groups and model cost before applying the plan.

After grouping, the model extracts up to three short context phrases per
changed goal. Each phrase must be a verbatim substring of the earlier goal.
The planner skips full labels and phrases already present in the shared goal
or conditions. Preview exposes proposed additions in `condition_details`.
Applying appends nonessential task conditions and refreshes the existing
condition key. No extra goal or condition key is created for a phrase.
When applicability changes, previous reviews stay in history and stop
counting as current. A label-only change preserves the current review.

For older libraries, `--migrate-aliases-only --apply` keeps the grouping fixed
and converts admitted units with a legacy `original_goal`. Normal application
also handles legacy labels in the selection. The transaction clears that
field and replaces the old index entries. History retains the previous text.
Reindexing alone drops alias keys without extracting details. Opening a
library does not run model calls or automatically migrate alias content.

## Decision points

Each selected unit links to one decision point, including units without a match.
The point ID is derived from the project, granularity and canonical label. A point
can have many answers. `decision_points` stores nodes and `decision_members`
stores membership edges. Both are added on opening an older SQLite library.
Populating them is opt-in. `decision_points` in a normalization report counts the
distinct points in the selected set, and `linked_units` counts newly bound units.

```python
point = lib.decision_point_for(unit_id)
if point:
    answers = [lib.get(uid) for uid in lib.decision_members(point.id)]
```

The canonical vector and FTS entry are stored once per point. The index owner
column retains its historical name `keys.unit_id` and can contain a point ID.
`store.keys(uid)` returns effective keys, including the inherited point key.
Each modality searches both owner types. A matching point contributes its
score to each member. The better of a direct match and inherited match wins,
and a member's direct score breaks ties. Rank fusion and selection receive
deduplicated unit IDs. Changing scope moves membership. Removing the last
member removes the node and its keys. Rebuilding the index embeds the shared
label once per point.

## Relations (`linker.py`)

Each relation records how it was established:

| Function | Relations | How |
|---|---|---|
| `link_provenance` | `derived_from` (unit → trajectory) | observed: the trajectories its evidence cites |
| `link_similar` | `similar_to` | admitted units of the same form whose guidance nearly matches (by vector cosine with an embedder, or content-word sequence similarity without one) |
| `link_variants` | `variant_of` | admitted units of the same form sharing an observed symptom or trigger `when` under distinct sub-conditions (enabling automatic region discovery) |
| `link_judged` | `requires` (`required_by`), `conflicts_with`, `alternative_to`, `specializes`, `variant_of` | one model call per newly admitted unit against its nearest hybrid lexical+vector neighbours (`MaintenancePolicy.judge_relations`, `agentexp maintain --relate`) |

Selection acts on these: a unit is supplied with what it `requires` or not at all, one of two
`alternative_to` units is kept, and `conflicts_with` is flagged. `CorrectiveFormer` adds the observed
`fixed_by` link itself, `form()` adds the observed `implemented_by` from a lesson to the
procedure of the same run that carried it out (`formation.link_implementations`), and
maintenance adds the lineage relations.

## Tests

`tests/test_organization.py`.
