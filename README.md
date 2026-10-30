# AgentExp

**An experience library for LLM agents — from trajectories to experience.**

AgentExp lets an agent keep what it learned in earlier episodes and use it in later ones.
It forms experience from task trajectories, stores it as a typed graph, supplies situated
guidance for the current decision, and maintains the library as new evidence arrives.

It is the reference implementation of the survey
[*From Trajectories to Experience: A Survey of Experience-Driven LLM Agents*](https://www.preprints.org/manuscript/202610.0937)
([paper list](https://github.com/xiaohuiyan/awesome-experience-driven-agents)).

> Status: pre-release (`0.1.0.dev0`). The API may change.

## Install

```bash
pip install agentexp            # core: SQLite graph store, no external services
pip install "agentexp[all]"     # + Anthropic, OpenAI-compatible, and MCP integrations
```

## Concepts in one minute

An **experience unit** is `E = <g, c, e, r>`: the *guidance* it gives, the *conditions* under
which it applies, the *evidence* (trajectory segments) behind it, and an evaluation of its
*reliability*. Guidance takes one of three forms: a **precedent** (a past trajectory to consult),
a **lesson** (a conditional statement), or a **procedure** (reusable steps or code).

AgentExp separates the four lifecycle functions:

| Function | Call | Result |
|---|---|---|
| Formation | `lib.form(trajectory)` | candidate units — never admitted directly |
| Maintenance | `lib.maintain(candidates)` | admit, consolidate, refine, retire — all versioned |
| Utilization | `lib.utilize(task, history, context)` | situated guidance for this decision, or nothing |
| Organization | automatic | index keys and typed relations (`fixed_by`, `requires`, `derived_from`, …) |

See [docs/design.md](docs/design.md) for the full design.

## License

Apache-2.0
