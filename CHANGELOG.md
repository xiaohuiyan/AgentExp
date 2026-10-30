# Changelog

## Unreleased (0.1.0)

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
