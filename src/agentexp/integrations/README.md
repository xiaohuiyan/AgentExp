# `agentexp.integrations`

Connections between an experience library and agent frameworks or protocols. Spec:
[design.md §9](../../../docs/design.md#9-integrations).

## MCP server (`mcp_server.py`)

`agentexp mcp --db exp.db` gives any MCP client (Claude Code, Claude Desktop, Cursor, ...)
access to a library. The tools mirror the lifecycle:

| Tool | Lifecycle step |
|---|---|
| `exp_consult` | utilization: situated guidance for the current decision, plus a `usage_id` and an `episode_id` |
| `exp_revise` | adaptation after feedback (only when a model is configured with `--llm`) |
| `exp_feedback` | usage: which units were applied and how the episode ended |
| `exp_record_trajectory` | formation: the finished episode becomes candidates; links the episode's consultations by `episode_id` |
| `exp_propose` | one candidate written by the agent; it still goes through admission |
| `exp_show` | inspect a unit |

`exp_consult` takes `task`, `recent_steps`, `subgoal`, `tools_available`, `permissions`,
`facts`, `task_family`, `executor`, `next_action` (pass an action that is hard to undo before
taking it), `project` (name or id), and `episode_id`. `--judge` and `--min-relevance` tighten
selection.

`ExperienceTools` holds the tool logic independent of the transport, so it is tested without
an MCP client; `create_server` wraps it with the `mcp` extra (`pip install "agentexp[mcp]"`).

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

See [`examples/03_mcp_claude_code.md`](../../../examples/03_mcp_claude_code.md).

## Planned

Claude Agent SDK hooks, OpenAI Agents SDK, LangGraph, and export of procedures as Agent
Skills (design.md §9).

## Tests

`tests/test_mcp.py`.
