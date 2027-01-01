"""Agent integrations: MCP server, Claude Code / Antigravity hooks, and Python ReAct harness."""

from agentexp.integrations.antigravity_hooks import (
    AntigravityHookHandler,
    antigravity_hooks_settings,
)
from agentexp.integrations.attribution import infer_applied_units, resolve_applied_refs
from agentexp.integrations.claude_hooks import ClaudeHookHandler, claude_hooks_settings
from agentexp.integrations.harness import ExperienceHarness, HarnessSession, ReActAgent
from agentexp.integrations.mcp_server import ExperienceTools, create_server

__all__ = [
    "AntigravityHookHandler",
    "ClaudeHookHandler",
    "ExperienceHarness",
    "ExperienceTools",
    "HarnessSession",
    "ReActAgent",
    "antigravity_hooks_settings",
    "claude_hooks_settings",
    "create_server",
    "infer_applied_units",
    "resolve_applied_refs",
]
