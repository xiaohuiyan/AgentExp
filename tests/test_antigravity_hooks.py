"""Tests for Antigravity lifecycle hooks adapter and transcript.jsonl parser."""

from __future__ import annotations

import json
from pathlib import Path

from helpers import admit

from agentexp import (
    Conditions,
    EvidenceRef,
    ExperienceLibrary,
    ExperienceUnit,
    Lesson,
    Reliability,
    Step,
    Trajectory,
)
from agentexp.integrations.antigravity_hooks import (
    AntigravityHookHandler,
    antigravity_hooks_settings,
    format_antigravity_action,
    parse_transcript_turn,
)


def _admit_lesson(lib: ExperienceLibrary, text: str, when: str, goal: str = "Fix failing pytest") -> ExperienceUnit:
    seed = lib.add_trajectory(
        Trajectory(
            task="Fix failing pytest",
            steps=[Step(action="run: pytest", observation="ModuleNotFoundError", error="ModuleNotFoundError")],
            outcome="success",
        )
    )
    unit = ExperienceUnit(
        title=goal,
        goal=goal,
        guidance=Lesson(text=text, analysis="Missing declared dependency."),
        conditions=Conditions(when=when),
        evidence=[EvidenceRef(trajectory_id=seed.id, step_span=(0, 0))],
        reliability=Reliability(label_source="verifier").observe(supports=True),
        status="admitted",
    )
    return admit(lib.store, unit)


def test_format_antigravity_action_unquotes_compact_transcript_args():
    action = format_antigravity_action(
        "run_command", {"CommandLine": '"pytest tests/test_a.py -q"', "WaitMsBeforeAsync": "10000"}
    )
    assert action == "run: pytest tests/test_a.py -q"


def test_parse_transcript_turn_extracts_current_turn_steps_and_verifier(tmp_path: Path):
    transcript = tmp_path / "transcript.jsonl"
    rows = [
        # Earlier turn (should be skipped when after_step=4)
        {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nOld question\n</USER_REQUEST>"},
        {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Old answer", "model": "gemini-4-neon-high"},
        # Current turn
        {
            "step_index": 4,
            "type": "USER_INPUT",
            "content": "<USER_REQUEST>\nFix failing pytest in billing\n</USER_REQUEST>\n<ADDITIONAL_METADATA>...</ADDITIONAL_METADATA>",
        },
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "thinking": "Run pytest first to see the error.",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"pytest"'}}],
        },
        {
            "step_index": 6,
            "type": "GENERIC",
            "exit_code": 1,
            "content": "ERROR collecting tests/test_client.py\nModuleNotFoundError: No module named 'httpx'",
        },
        {
            "step_index": 7,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"pip install httpx"'}}],
        },
        {"step_index": 8, "type": "GENERIC", "exit_code": 0, "content": "Successfully installed httpx"},
        {
            "step_index": 9,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": '"pytest"'}}],
        },
        {"step_index": 10, "type": "GENERIC", "exit_code": 0, "content": "9 passed in 0.4s"},
        {
            "step_index": 11,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "content": "Installed httpx and verified pytest passes.",
        },
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    parsed = parse_transcript_turn(transcript, after_step=4)
    assert parsed["task"] == "Fix failing pytest in billing"
    assert parsed["model"] == "gemini-4-neon-high"
    assert parsed["output"] == "Installed httpx and verified pytest passes."
    assert len(parsed["steps"]) == 3
    assert parsed["steps"][0].action == "run: pytest"
    assert parsed["steps"][0].error and "ModuleNotFoundError" in parsed["steps"][0].error
    assert parsed["steps"][1].action == "run: pip install httpx"
    assert parsed["steps"][2].error is None
    assert parsed["verifier"] == {"outcome": "success", "text": "9 passed in 0.4s"}


def test_antigravity_hook_lifecycle_strict_schema_and_ground_truth_learning(tmp_path: Path):
    transcript = tmp_path / "transcript.jsonl"
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nFix failing pytest\n</USER_REQUEST>"},
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest"}}],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "exit_code": 1,
            "content": "ModuleNotFoundError: No module named 'httpx'",
        },
        {
            "step_index": 3,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pip install -e ."}}],
        },
        {"step_index": 4, "type": "GENERIC", "exit_code": 0, "content": "Successfully installed"},
        {
            "step_index": 5,
            "type": "PLANNER_RESPONSE",
            "model": "gemini-4-neon-high",
            "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest"}}],
        },
        {"step_index": 6, "type": "GENERIC", "exit_code": 0, "content": "5 passed"},
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    with ExperienceLibrary.open(":memory:") as lib:
        _admit_lesson(
            lib,
            "Install declared dependencies with pip install -e . when pytest hits ModuleNotFoundError.",
            "pytest fails with ModuleNotFoundError",
        )
        handler = AntigravityHookHandler(lib, auto_maintain=False)

        # 1. PreInvocation (invocationNum=0) injects systemMessage in strict Antigravity format
        pre0 = handler.handle(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-1",
                "invocationNum": 0,
                "initialNumSteps": 0,
                "lastUserInput": "Fix failing pytest",
                "cwd": str(tmp_path),
            }
        )
        assert list(pre0.keys()) == ["injectSteps"]
        assert "pip install -e ." in pre0["injectSteps"][0]["systemMessage"]["systemMessage"]

        # 2. PreInvocation (invocationNum=1) with no pending error is a no-op
        assert (
            handler.handle(
                {
                    "hookEventName": "PreInvocation",
                    "conversationId": "conv-1",
                    "invocationNum": 1,
                    "lastUserInput": "Fix failing pytest",
                }
            )
            == {}
        )

        # 3. PostToolUse with error flags next PreInvocation for error recovery consultation
        assert (
            handler.handle(
                {
                    "hookEventName": "PostToolUse",
                    "conversationId": "conv-1",
                    "toolCall": {"name": "run_command", "args": {"CommandLine": "pytest"}},
                    "error": "ModuleNotFoundError: No module named 'httpx'",
                }
            )
            == {}
        )
        pre2 = handler.handle(
            {
                "hookEventName": "PreInvocation",
                "conversationId": "conv-1",
                "invocationNum": 2,
                "lastUserInput": "Fix failing pytest",
            }
        )
        assert "injectSteps" in pre2

        # 4. PreToolUse on irreversible command prompts with strict {"decision": "ask", "reason": ...}
        pre_tool = handler.handle(
            {
                "hookEventName": "PreToolUse",
                "conversationId": "conv-1",
                "toolCall": {"name": "run_command", "args": {"CommandLine": "git reset --hard HEAD"}},
            }
        )
        assert set(pre_tool.keys()) <= {"decision", "reason"}

        # 5. Stop with fullyIdle=False or USER_CANCELED skips learning
        assert (
            handler.handle(
                {
                    "hookEventName": "Stop",
                    "conversationId": "conv-1",
                    "fullyIdle": False,
                    "transcriptPath": str(transcript),
                }
            )
            == {}
        )
        assert len(lib.store.list_trajectories()) == 1  # only the seed trajectory

        # 6. Normal Stop returns {} and records the real transcript trajectory + candidates
        stop_out = handler.handle(
            {
                "hookEventName": "Stop",
                "conversationId": "conv-1",
                "fullyIdle": True,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": str(transcript),
            }
        )
        assert stop_out == {}
        trajs = lib.store.list_trajectories()
        assert len(trajs) == 2
        recorded = trajs[-1]
        assert recorded.executor.agent == "antigravity"
        assert recorded.executor.model == "gemini-4-neon-high"
        assert recorded.outcome == "success"
        assert len(recorded.steps) == 3


def test_antigravity_stop_skips_pure_chat_turn_without_tools(tmp_path: Path):
    transcript = tmp_path / "chat.jsonl"
    rows = [
        {"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\nHello\n</USER_REQUEST>"},
        {"step_index": 1, "type": "PLANNER_RESPONSE", "content": "Hi there!"},
    ]
    transcript.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with ExperienceLibrary.open(":memory:") as lib:
        handler = AntigravityHookHandler(lib, auto_maintain=False)
        out = handler.handle(
            {
                "hookEventName": "Stop",
                "conversationId": "conv-chat",
                "fullyIdle": True,
                "terminationReason": "NO_TOOL_CALL",
                "transcriptPath": str(transcript),
            }
        )
        assert out == {}
        assert lib.store.list_trajectories() == []


def test_antigravity_hooks_settings_structure():
    cfg = antigravity_hooks_settings(
        "C:\\Users\\y\\.agentexp\\exp.db", llm="openai", executable="agentexp"
    )
    assert "agentexp" in cfg
    entry = cfg["agentexp"]
    assert set(entry.keys()) == {"PreInvocation", "PreToolUse", "PostToolUse", "Stop"}
    assert entry["PreToolUse"][0]["matcher"] == "run_command"
    assert entry["PostToolUse"][0]["matcher"] == "run_command"
    assert "--background" in entry["Stop"][0]["command"]
    assert "--background" not in entry["PreInvocation"][0]["command"]


def test_agy_hook_cli_handles_utf8_bom_and_config_output(tmp_path: Path):
    from typer.testing import CliRunner

    from agentexp.cli import app

    runner = CliRunner()
    db = str(tmp_path / "nested" / "exp.db")

    cfg_res = runner.invoke(app, ["agy-hooks-config", "--db", db, "--llm", "openai:gpt-4o-mini"])
    assert cfg_res.exit_code == 0, cfg_res.output
    parsed_cfg = json.loads(cfg_res.output)
    assert "agentexp" in parsed_cfg

    payload = "\ufeff" + json.dumps(
        {
            "hookEventName": "PreInvocation",
            "conversationId": "cli-conv",
            "invocationNum": 0,
            "initialNumSteps": 0,
            "lastUserInput": "Run tests",
            "cwd": str(tmp_path),
        }
    )
    res = runner.invoke(app, ["agy-hook", "--db", db, "--embedder", "bm25"], input=payload)
    assert res.exit_code == 0, res.output
    assert json.loads(res.output) == {}
    assert Path(db).is_file()
