"""Tests for Phase 3: async/scheduled MCP, Claude Code lifecycle hooks, and ReAct harness."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from helpers import admit
from typer.testing import CliRunner

from agentexp import Context, ExperienceLibrary, Trajectory
from agentexp.cli import app
from agentexp.evaluation import EvalTask, stream_comparison
from agentexp.integrations import (
    ClaudeHookHandler,
    ExperienceHarness,
    ExperienceTools,
    ReActAgent,
    claude_hooks_settings,
)
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Conditions, ExperienceUnit, Lesson


def test_mcp_background_learning_sweep_schedule_item_map_and_behavioral_attribution(
    repair_trajectory: Trajectory,
):
    lib = ExperienceLibrary.open(":memory:", sweep_every=3)
    unit = admit(
        lib.store,
        ExperienceUnit(
            guidance=Lesson(
                text="Run pip install -r requirements.txt before rerunning pytest."
            ),
            conditions=Conditions(when="ModuleNotFoundError in pytest"),
        ),
    )
    tools = ExperienceTools(lib, background=True)
    try:
        consulted = tools.consult(
            task="Make the failing shop-api tests pass",
            recent_steps=[
                {
                    "action": "run: pytest",
                    "observation": "ModuleNotFoundError: No module named 'requests'",
                    "error": "ModuleNotFoundError: No module named 'requests'",
                }
            ],
        )
        assert consulted["item_map"] == {"1": unit.id}

        # Recording without exp_feedback queues background learning and infers applied units.
        recorded = tools.record_trajectory(
            task="Make the failing shop-api tests pass",
            steps=[s.model_dump() for s in repair_trajectory.steps],
            outcome="success",
            feedback="12 passed",
            feedback_source="verifier",
            episode_id=consulted["episode_id"],
        )
        assert recorded["status"] == "queued"
        tools.wait(timeout=5.0)
        assert tools.background_errors == []

        ev = lib.store.get_usage(consulted["usage_id"])
        assert ev is not None and ev.applied == [unit.id]
        assert lib.utility(unit.id).observations == 1
        assert int(lib.store.get_meta("episodes_since_sweep") or 0) == 1

        # Explicit 1-based item numbers in exp_feedback also resolve to unit ids.
        second = tools.consult(
            task="Make the failing shop-api tests pass",
            recent_steps=[
                {
                    "action": "run: pytest",
                    "observation": "ModuleNotFoundError: No module named 'yaml'",
                    "error": "ModuleNotFoundError: No module named 'yaml'",
                }
            ],
        )
        fb = tools.feedback(second["usage_id"], outcome="success", applied=["1"])
        assert fb["applied"] == [second["item_map"]["1"]]
    finally:
        tools.close()


def test_claude_hooks_across_cli_subprocesses_scope_cwd_trigger_and_verify(tmp_path: Path):
    runner = CliRunner()
    db = str(tmp_path / "hooks.db")
    repo_dir = tmp_path / "repos" / "shop-api"
    sub_dir = repo_dir / "src"
    sub_dir.mkdir(parents=True)

    with ExperienceLibrary.open(db) as lib:
        proj = lib.create_project("shop-api", path=str(repo_dir))
        pitfall = admit(
            lib.store,
            ExperienceUnit(
                guidance=Lesson(text="Never rm -rf build CacheDir; clean artifacts selectively."),
                conditions=Conditions(when="rm -rf build directory"),
                project=proj.id,
                reminder="Preserve incremental build cache.",
            ),
        )
        fix_lesson = admit(
            lib.store,
            ExperienceUnit(
                guidance=Lesson(
                    text="Install declared dependencies with pip install -r requirements.txt."
                ),
                conditions=Conditions(when="pytest fails with ModuleNotFoundError"),
                project=proj.id,
            ),
        )

    def send_hook(name: str, payload: dict) -> dict:
        event_file = tmp_path / f"{name}.json"
        event_file.write_text(json.dumps(payload), encoding="utf-8")
        res = runner.invoke(app, ["hook", "--db", db, "--input-file", str(event_file)])
        assert res.exit_code == 0, res.output
        return json.loads(res.output)

    # 1. UserPromptSubmit resolves project via cwd -> repo_dir parent match.
    r_start = send_hook(
        "prompt",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Fix pytest ModuleNotFoundError in shop-api",
        },
    )
    assert "hookSpecificOutput" in r_start
    assert "pip install -r requirements.txt" in r_start["hookSpecificOutput"]["additionalContext"]

    # 2. Routine PreToolUse does not fire BeforeIrreversibleTrigger.
    r_pre_safe = send_hook(
        "pre_safe",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "PreToolUse",
            "tool_name": "Read",
            "tool_input": {"file_path": "requirements.txt"},
        },
    )
    assert r_pre_safe == {}

    # 3. Destructive Bash PreToolUse fires BeforeIrreversibleTrigger and supplies pitfall + reminder.
    r_pre_danger = send_hook(
        "pre_danger",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "rm -rf build/"},
        },
    )
    ctx_danger = r_pre_danger["hookSpecificOutput"]["additionalContext"]
    assert "CacheDir" in ctx_danger and "Preserve incremental build cache." in ctx_danger
    del pitfall

    # 4. PostToolUse on failed pytest fires ErrorTrigger.
    r_post_err = send_hook(
        "post_err",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "PostToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest"},
            "tool_response": {
                "stdout": "",
                "stderr": "ModuleNotFoundError: No module named 'yaml'",
                "returncode": 1,
            },
        },
    )
    assert "pip install -r requirements.txt" in r_post_err["hookSpecificOutput"]["additionalContext"]

    # 5. Repair action + passing pytest verifier.
    send_hook(
        "post_fix",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "PostToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "pip install -r requirements.txt"},
            "tool_response": {"stdout": "Successfully installed pyyaml", "returncode": 0},
        },
    )
    r_post_ok = send_hook(
        "post_ok",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "PostToolUse",
            "tool_name": "Bash",
            "tool_input": {"command": "pytest -q"},
            "tool_response": {"stdout": "6 passed in 0.15s", "returncode": 0},
        },
    )
    assert r_post_ok == {}

    # 6. Stop closes episode with verifier verdict, infers applied unit, and forms scoped units.
    r_stop = send_hook(
        "stop",
        {
            "session_id": "sess_1",
            "cwd": str(sub_dir),
            "hook_event_name": "Stop",
            "last_assistant_message": "Installed declared dependencies; tests pass.",
        },
    )
    traj_id = r_stop["recorded_trajectory_id"]
    with ExperienceLibrary.open(db, register_mechanism=False) as lib:
        traj = lib.store.get_trajectory(traj_id)
        assert traj is not None
        assert traj.outcome == "success" and traj.label_source() == "verifier"
        assert traj.project == proj.id
        assert lib.utility(fix_lesson.id).observations == 1
        formed_from_stop = [
            u for u in lib.units(status="admitted") if any(e.trajectory_id == traj_id for e in u.evidence)
        ]
        assert formed_from_stop and {u.project for u in formed_from_stop} == {proj.id}

    cfg_out = runner.invoke(app, ["hooks-config", "--db", db, "--llm", "glm"])
    assert cfg_out.exit_code == 0
    cfg = json.loads(cfg_out.output)
    assert set(cfg["hooks"]) == {
        "UserPromptSubmit",
        "PreToolUse",
        "PostToolUse",
        "PostToolUseFailure",
        "Stop",
    }
    assert claude_hooks_settings(db, background=False)["hooks"]["Stop"]


def test_claude_hook_handler_loop_trigger_in_memory():
    lib = ExperienceLibrary.open(":memory:")
    admit(
        lib.store,
        ExperienceUnit(
            guidance=Lesson(text="Pass --non-interactive when deploy.sh hangs waiting for input."),
            conditions=Conditions(when="deploy command repeated without progress"),
        ),
    )
    handler = ClaudeHookHandler(lib)
    handler.handle({"session_id": "s", "hook_event_name": "UserPromptSubmit", "prompt": "deploy"})
    payload = {
        "session_id": "s",
        "hook_event_name": "PostToolUse",
        "tool_name": "Bash",
        "tool_input": {"command": "deploy.sh"},
        "tool_response": "waiting...",
    }
    assert handler.handle(payload) == {}
    assert handler.handle(payload) == {}
    third = handler.handle(payload)
    assert "hookSpecificOutput" in third


def test_experience_harness_and_react_agent_stream_comparison():
    lib = ExperienceLibrary.open(":memory:", sweep_every=2)
    harness = ExperienceHarness(
        {
            "explode": lambda: (_ for _ in ()).throw(RuntimeError("disk full")),
            "cleanup": lambda: "freed 2GB",
        },
        library=lib,
        context=Context(executor="test-model"),
    )
    sess = harness.session("Clean up workspace", mode="closed_loop")
    sess.start()
    step1, _ = sess.call_tool("explode")
    assert step1.error == "RuntimeError: disk full"
    step2, _ = sess.call_tool("cleanup")
    assert step2.error is None
    finished = sess.finish("done", verify=lambda steps, _: (len(steps) == 2, "cleaned"))
    assert finished.outcome == "success" and finished.label_source() == "verifier"

    # Multi-step ReActAgent evaluated via downstream stream_comparison.
    class MiniEnv:
        def __init__(self, pkg: str) -> None:
            self.pkg = pkg
            self.fixed = False

        def tools(self):
            def run_tests() -> str:
                if not self.fixed:
                    return f"ModuleNotFoundError: No module named {self.pkg!r}"
                return "4 passed"

            def install_deps() -> str:
                self.fixed = True
                return f"installed {self.pkg}"

            def touch_code() -> str:
                return "edited file"

            return {
                "run_tests": run_tests,
                "install_deps": install_deps,
                "touch_code": touch_code,
            }

    def policy_llm(explore: bool) -> ScriptedLLM:
        local = threading.local()

        def act(prompt: str) -> str:
            sys_prompt = getattr(local, "sys", "") or ""
            has_exp = (
                "Experience from earlier tasks" in prompt
                or "Experience from earlier tasks" in sys_prompt
                or explore
            )
            if "] action: run_tests" not in prompt:
                return json.dumps({"tool": "run_tests", "args": {}})
            if "] observation: 4 passed" in prompt:
                return json.dumps({"answer": "green", "applied": [1] if has_exp else None})
            if has_exp and "] action: install_deps" not in prompt:
                return json.dumps({"tool": "install_deps", "args": {}})
            if has_exp:
                return json.dumps({"tool": "run_tests", "args": {}})
            return json.dumps({"tool": "touch_code", "args": {}})

        class SysLLM(ScriptedLLM):
            def complete(self, prompt: str, *, system: str | None = None, max_tokens=None) -> str:
                local.sys = system
                return super().complete(prompt, system=system, max_tokens=max_tokens)

        return SysLLM(act, name="react-test")

    seed_lib = ExperienceLibrary.open(":memory:", sweep_every=2)
    seed_env = MiniEnv("requests")
    ReActAgent(policy_llm(explore=True), seed_env.tools(), max_steps=5).run(
        "Make failing tests pass",
        library=seed_lib,
        mode="closed_loop",
        task_family="py-deps",
        verify=lambda steps, _: any("4 passed" in s.observation for s in steps),
    )
    assert seed_lib.units(status="admitted")

    agent = ReActAgent(policy_llm(explore=False), {}, max_steps=4)
    eval_fn = agent.as_eval_agent(tools_factory=lambda t: MiniEnv(t.id).tools())
    tasks = [
        EvalTask(
            f"Make {pkg} tests pass",
            family="py-deps",
            id=pkg,
            verify=lambda traj: any("4 passed" in s.observation for s in traj.steps),
        )
        for pkg in ("yaml", "toml")
    ]
    report = stream_comparison(eval_fn, seed_lib, tasks, window=2, no_experience=True)
    updating = [r.success for r in report.runs if r.condition == "updating"]
    none_ctrl = [r.success for r in report.runs if r.condition == "none"]
    assert updating == [True, True]
    assert none_ctrl == [False, False]
