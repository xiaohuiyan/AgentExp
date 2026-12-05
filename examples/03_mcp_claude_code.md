# Use AgentExp from Claude Code (or any MCP client)

`agentexp mcp` serves a library over stdio with five tools:

| Tool | Lifecycle function | What it does |
|---|---|---|
| `exp_consult` | utilization | Supplies guidance for the current decision, or none, with a `usage_id`. |
| `exp_feedback` | utilization → maintenance | Reports the outcome and which `unit_ids` the agent actually followed. |
| `exp_record_trajectory` | formation (+ maintenance) | Turns a finished episode into candidates; by default maintenance runs right after. |
| `exp_propose` | formation | Submits one candidate; it must cite a trajectory to be admitted. |
| `exp_show` | inspection | Shows a unit's guidance, conditions, evidence, reliability, history, and usage. |

## Install

```bash
pip install "agentexp[mcp]"
```

## Register with Claude Code

```bash
claude mcp add agentexp -- agentexp mcp --db ~/.agentexp/exp.db
```

To form lessons with an LLM instead of the offline heuristics, add `--llm anthropic`
(uses your Anthropic credentials), `--llm glm`, `--llm deepseek`, or
`--llm openai:<model>@<base_url>`. By default maintenance admits what each recorded episode
formed right away; `--no-auto-maintain` leaves the candidates for `agentexp maintain`.

## Register with Claude Desktop

Add to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "agentexp": {
      "command": "agentexp",
      "args": ["mcp", "--db", "/path/to/exp.db"]
    }
  }
}
```

## Tell the agent when to use it

The server sends these instructions to the client; you can repeat them in `CLAUDE.md`:

- Call `exp_consult` at the start of a task, after an unexpected error, and before an action
  that is hard to undo. Check what it returns against current observations; current
  observations take precedence. Reuse the returned `episode_id` for later consultations of
  the same task.
- When the task ends, call `exp_feedback` with each `usage_id`, the outcome, and the
  `unit_ids` you actually followed.
- Then call `exp_record_trajectory` with your actions, observations, the outcome, and the
  `episode_id`.

With `agentexp mcp --llm <spec>`, `exp_revise` re-adapts supplied guidance after feedback;
add `--judge` to let the model decide which retrieved experience fits, and `--background` so
`exp_record_trajectory` queues formation and maintenance asynchronously instead of blocking
the tool response. `exp_consult` also returns `item_map` (`{"1": "exp_...", ...}`), and
`exp_feedback` accepts either unit ids or 1-based item numbers (`["1"]`); when `exp_feedback`
was omitted, `exp_record_trajectory` infers applied units from the recorded actions.

If one library serves several repositories, also tell the agent to pass the `project` (name or
id) it works in to `exp_consult` and `exp_record_trajectory`: that project's experience ranks
first, and what is learned is scoped to it. Create projects with
`agentexp projects --add <name>`; an unknown project is ignored (general scope).

Outcomes the agent reports about itself are recorded as self-assessed
(`feedback_source="self"`). Pass `feedback_source="verifier"` when a test run or another
independent check decided the outcome; maintenance can weigh the two differently
(`MaintenancePolicy(defer_self_labeled=True)`).

## Zero-friction alternative: Claude Code lifecycle hooks

Instead of relying on the agent to remember `exp_consult` and `exp_record_trajectory`, wire
AgentExp directly into Claude Code's lifecycle hooks (`UserPromptSubmit`, `PreToolUse`,
`PostToolUse`, `PostToolUseFailure`, `Stop`). Hooks consult automatically at task start,
before destructive `Bash` commands, and after tool errors, capture ground-truth tool steps and
test-runner (`pytest`, `cargo test`, `npm test`, ...) verdicts, and learn in a detached
background process on `Stop`:

```bash
agentexp hooks-config --db ~/.agentexp/exp.db --llm glm
```

Merge the printed `"hooks"` object into `~/.claude/settings.json` (or `.claude/settings.json`
in a repository). When you register projects with paths (`agentexp projects --add shop-api`),
hooks automatically scope consultations and learned units by matching Claude Code's working
directory (`cwd`).

## Inspect the library

```bash
agentexp stats --db ~/.agentexp/exp.db
agentexp list --db ~/.agentexp/exp.db --status admitted
agentexp maintain --db ~/.agentexp/exp.db --dry-run
```
