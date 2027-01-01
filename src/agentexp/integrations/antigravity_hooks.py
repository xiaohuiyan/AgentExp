"""Antigravity lifecycle hooks adapter: zero-friction experience consultation and ground-truth
trajectory capture from Antigravity's ``hooks.json`` events and ``transcript.jsonl`` logs.

Antigravity passes camelCase JSON on stdin and strictly validates camelCase protojson on stdout:
- ``PreInvocation`` (gated on ``invocationNum == 0`` or pending error/loop) injects guidance via
  ``{"injectSteps": [{"systemMessage": {"systemMessage": ...}}]}``;
- ``PreToolUse`` (matched on ``run_command``) warns on irreversible actions with
  ``{"decision": "ask", "reason": ...}`` when relevant experience exists;
- ``PostToolUse`` (matched on ``run_command``) flags command errors/loops for the next
  ``PreInvocation`` and always returns ``{}``;
- ``Stop`` extracts the completed turn's real tool steps from ``transcriptPath`` and spawns
  detached background learning (``_learn-trajectory``), returning ``{}``.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agentexp.integrations.attribution import infer_applied_units
from agentexp.integrations.claude_hooks import (
    _VERIFIER_RE,
    _render_hook_context,
    _spawn_detached_learning,
    resolve_project_for_cwd,
)
from agentexp.io.trajectories import extract_error
from agentexp.library import ExperienceLibrary
from agentexp.model import Executor, Feedback, FeedbackSource, Outcome, Step, Trajectory, new_id
from agentexp.utilization import (
    AnyTrigger,
    BeforeIrreversibleTrigger,
    Context,
    ErrorTrigger,
    LoopTrigger,
    TriggerState,
)

_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_SHELL_TOOLS = frozenset({"run_command", "bash", "shell", "command"})


def _unquote_arg(value: Any) -> Any:
    """Compact Antigravity transcripts sometimes store string args JSON-encoded twice."""
    if isinstance(value, str) and len(value) >= 2 and value[0] == '"' and value[-1] == '"':
        try:
            decoded = json.loads(value)
            if isinstance(decoded, str):
                return decoded
        except ValueError:
            pass
    return value


def _clean_args(raw_args: Any) -> Any:
    if isinstance(raw_args, Mapping):
        return {str(k): _unquote_arg(v) for k, v in raw_args.items()}
    return _unquote_arg(raw_args)


def _extract_command_line(tool_name: str, tool_args: Any) -> str:
    if tool_name.lower() not in _SHELL_TOOLS:
        return ""
    args = _clean_args(tool_args)
    if isinstance(args, Mapping):
        for key in ("CommandLine", "command", "cmd"):
            val = args.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
    elif isinstance(args, str):
        return args.strip()
    return ""


def format_antigravity_action(tool_name: str, tool_args: Any) -> str:
    """Format an Antigravity tool call so formation/triggers recognize shell and file actions."""
    cmd = _extract_command_line(tool_name, tool_args)
    if cmd:
        return f"run: {cmd}"
    args = _clean_args(tool_args)
    if isinstance(args, Mapping):
        # Keep concise, deterministic args without huge file payloads.
        compact = {
            k: (v[:200] + "..." if isinstance(v, str) and len(v) > 200 else v)
            for k, v in args.items()
        }
        return f"{tool_name}({json.dumps(compact, ensure_ascii=False)})"
    if isinstance(args, str) and args.strip():
        return f"{tool_name}({args.strip()[:200]})"
    return tool_name


def _unwrap_user_request(content: str) -> str:
    match = _USER_REQUEST_RE.search(content)
    if match:
        return match.group(1).strip()
    return content.strip()


def _verdict_for_command(cmd: str, observation: str, error: str | None) -> dict[str, str] | None:
    if not cmd or not _VERIFIER_RE.search(cmd):
        return None
    outcome: Outcome = "failure" if error else "success"
    lines = observation.strip().splitlines()
    summary = (error or (lines[-1] if lines else cmd))[:240]
    return {"outcome": outcome, "text": summary}


def parse_transcript_turn(
    transcript_path: str | Path | None,
    *,
    after_step: int | None = None,
    fallback_task: str = "",
) -> dict[str, Any]:
    """Extract the current turn's ground-truth steps from an Antigravity ``transcript.jsonl``."""
    result: dict[str, Any] = {
        "task": fallback_task.strip(),
        "steps": [],
        "tools": [],
        "output": None,
        "model": "",
        "verifier": None,
    }
    if not transcript_path:
        return result
    path = Path(transcript_path)
    if not path.is_file():
        return result

    entries: list[dict[str, Any]] = []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except ValueError:
                    continue
                if isinstance(item, dict):
                    entries.append(item)
    except OSError:
        return result

    if not entries:
        return result

    # Locate the USER_INPUT that started the current turn.
    start_idx = 0
    user_positions = [i for i, e in enumerate(entries) if e.get("type") == "USER_INPUT"]
    if after_step is not None and after_step > 0:
        before = [
            i for i in user_positions if isinstance(entries[i].get("step_index"), int)
            and entries[i]["step_index"] <= after_step
        ]
        if before:
            start_idx = before[-1]
        else:
            start_idx = next(
                (
                    i
                    for i, e in enumerate(entries)
                    if isinstance(e.get("step_index"), int) and e["step_index"] >= after_step
                ),
                user_positions[-1] if user_positions else 0,
            )
    elif user_positions:
        start_idx = user_positions[-1]

    turn_entries = entries[start_idx:]
    steps: list[Step] = []
    tools: list[str] = []
    pending_calls: list[tuple[int, str, str]] = []  # (step_pos, tool_name, cmd)
    last_output: str | None = None
    model = ""
    verifier: dict[str, str] | None = None

    for entry in turn_entries:
        etype = entry.get("type")
        if etype == "USER_INPUT":
            text = _unwrap_user_request(str(entry.get("content") or ""))
            if text:
                result["task"] = text
        elif etype == "PLANNER_RESPONSE":
            if isinstance(entry.get("model"), str) and entry["model"]:
                model = entry["model"]
            thinking = str(entry.get("thinking") or "").strip() or None
            calls = entry.get("tool_calls") or []
            if calls:
                pending_calls = []
                for idx, call in enumerate(calls):
                    if not isinstance(call, Mapping):
                        continue
                    name = str(call.get("name") or "tool")
                    args = call.get("args")
                    action = format_antigravity_action(name, args)
                    cmd = _extract_command_line(name, args)
                    if name not in tools:
                        tools.append(name)
                    thought = thinking[:600] if idx == 0 and thinking else None
                    step = Step(action=action, thought=thought)
                    pending_calls.append((len(steps), name, cmd))
                    steps.append(step)
            elif isinstance(entry.get("content"), str) and entry["content"].strip():
                last_output = entry["content"].strip()
        elif etype == "GENERIC" and pending_calls:
            step_pos, _name, cmd = pending_calls.pop(0)
            obs = str(entry.get("content") or "")
            raw_exit = entry.get("exit_code")
            exit_code = raw_exit if isinstance(raw_exit, int) else None
            status = str(entry.get("status") or "")
            error = extract_error(obs)
            if error is None and exit_code not in (None, 0):
                tail = obs.strip().splitlines()
                detail = tail[-1][:240] if tail else "non-zero exit"
                error = f"exit code {exit_code}: {detail}"
            if error is None and status.upper() == "ERROR":
                tail = obs.strip().splitlines()
                error = (tail[-1] if tail else "tool error")[:300]
            steps[step_pos] = steps[step_pos].model_copy(
                update={"observation": obs[:4000], "error": error}
            )
            verdict = _verdict_for_command(cmd, obs, error)
            if verdict is not None:
                verifier = verdict

    result.update(
        {
            "steps": steps,
            "tools": tools,
            "output": last_output,
            "model": model,
            "verifier": verifier,
        }
    )
    return result


def _inject_system_message(text: str) -> dict[str, Any]:
    if not text.strip():
        return {}
    return {"injectSteps": [{"systemMessage": {"systemMessage": text}}]}


class AntigravityHookHandler:
    """Stateful-via-SQLite handler for Antigravity ``hooks.json`` events."""

    def __init__(
        self,
        library: ExperienceLibrary,
        *,
        project: str | None = None,
        executor: str = "antigravity",
        auto_maintain: bool = True,
        spawn_background: bool = False,
        db_path: str | None = None,
        llm_spec: str | None = None,
        embedder_spec: str = "auto",
    ) -> None:
        self.library = library
        self.project_override = project
        self.executor = executor
        self.auto_maintain = auto_maintain
        self.spawn_background = spawn_background
        self.db_path = db_path
        self.llm_spec = llm_spec
        self.embedder_spec = embedder_spec
        self._pre_trigger = BeforeIrreversibleTrigger()
        self._post_trigger = AnyTrigger(ErrorTrigger(), LoopTrigger())

    def handle(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        event_name = str(payload.get("hookEventName") or payload.get("event") or "")
        session_id = str(payload.get("conversationId") or "default")
        cwd = payload.get("cwd")
        cwd_str = str(cwd) if isinstance(cwd, str) else None
        if not cwd_str:
            ws = payload.get("workspacePaths")
            if isinstance(ws, list) and ws and isinstance(ws[0], str):
                cwd_str = ws[0]

        if event_name == "PreInvocation":
            return self._on_pre_invocation(session_id, cwd_str, payload)
        if event_name == "PreToolUse":
            return self._on_pre_tool(session_id, payload)
        if event_name == "PostToolUse":
            return self._on_post_tool(session_id, cwd_str, payload)
        if event_name == "Stop":
            return self._on_stop(session_id, cwd_str, payload)
        return {}

    def _meta_key(self, session_id: str) -> str:
        return f"agy_hook_session:{session_id}"

    def _load_state(self, session_id: str) -> dict[str, Any] | None:
        raw = self.library.store.get_meta(self._meta_key(session_id))
        if not raw or raw == "null":
            return None
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else None
        except ValueError:
            return None

    def _save_state(self, session_id: str, state: dict[str, Any] | None) -> None:
        self.library.store.set_meta(
            self._meta_key(session_id), json.dumps(state) if state is not None else "null"
        )

    def _context(self, state: Mapping[str, Any]) -> Context:
        tools = list(state.get("tools") or [])
        return Context(
            tools=tools or None,
            executor=str(state.get("model") or self.executor),
            project=state.get("project"),
        )

    def _on_pre_invocation(
        self, session_id: str, cwd: str | None, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        inv_num = payload.get("invocationNum", 0)
        if not isinstance(inv_num, int):
            inv_num = 0
        task = str(payload.get("lastUserInput") or "").strip()
        model = str(payload.get("modelName") or "").strip()

        if inv_num == 0:
            if not task:
                return {}
            project_id = resolve_project_for_cwd(self.library, cwd, self.project_override)
            initial_steps = payload.get("initialNumSteps")
            start_step = initial_steps if isinstance(initial_steps, int) else None
            episode_id = new_id("ep")
            state: dict[str, Any] = {
                "episode_id": episode_id,
                "task": task,
                "project": project_id,
                "model": model or self.executor,
                "start_step_index": start_step,
                "tools": [],
                "steps": [],
                "usage_ids": [],
                "pending_consult": False,
                "pending_reason": "",
            }
            guidance = self.library.utilize(
                task,
                [],
                self._context(state),
                episode_id=episode_id,
            )
            if guidance.usage_id:
                state["usage_ids"].append(guidance.usage_id)
            self._save_state(session_id, state)
            return _inject_system_message(_render_hook_context(guidance))

        # Follow-up model calls in the same turn: consult only when PostToolUse flagged an error
        # or loop so normal tool rounds add zero retrieval overhead.
        state = self._load_state(session_id)
        if state is None or not state.get("pending_consult"):
            return {}
        state["pending_consult"] = False
        reason = str(state.pop("pending_reason", "") or "")
        steps = [Step(**s) for s in state.get("steps") or []]
        subgoal = reason if "loop:" in reason else None
        guidance = self.library.utilize(
            state["task"],
            steps,
            self._context(state),
            subgoal=subgoal,
            trigger=self._post_trigger,
            episode_id=state["episode_id"],
        )
        if guidance.usage_id:
            state["usage_ids"].append(guidance.usage_id)
        self._save_state(session_id, state)
        return _inject_system_message(_render_hook_context(guidance))

    def _on_pre_tool(self, session_id: str, payload: Mapping[str, Any]) -> dict[str, Any]:
        tool_call = payload.get("toolCall")
        if not isinstance(tool_call, Mapping):
            return {}
        tool_name = str(tool_call.get("name") or "tool")
        action = format_antigravity_action(tool_name, tool_call.get("args"))
        state = self._load_state(session_id)
        task = str(state["task"]) if state else str(payload.get("lastUserInput") or "")
        steps = [Step(**s) for s in state.get("steps") or []] if state else []
        decision = self._pre_trigger.decide(
            TriggerState(task=task, history=steps, next_action=action)
        )
        if not decision.consult:
            return {}
        ctx = self._context(state) if state else Context(executor=self.executor)
        ep_id = state["episode_id"] if state else None
        guidance = self.library.utilize(
            task,
            steps,
            ctx,
            next_action=action,
            trigger=self._pre_trigger,
            episode_id=ep_id,
        )
        if state is not None and guidance.usage_id:
            state["usage_ids"].append(guidance.usage_id)
            self._save_state(session_id, state)
        rendered = _render_hook_context(guidance)
        if not rendered.strip():
            return {}
        return {"decision": "ask", "reason": rendered[:1500]}

    def _on_post_tool(
        self, session_id: str, cwd: str | None, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        tool_call = payload.get("toolCall")
        if not isinstance(tool_call, Mapping):
            return {}
        tool_name = str(tool_call.get("name") or "tool")
        action = format_antigravity_action(tool_name, tool_call.get("args"))
        error = str(payload.get("error") or "").strip() or None
        state = self._load_state(session_id)
        if state is None:
            project_id = resolve_project_for_cwd(self.library, cwd, self.project_override)
            state = {
                "episode_id": new_id("ep"),
                "task": str(payload.get("lastUserInput") or "(session task)"),
                "project": project_id,
                "model": str(payload.get("modelName") or self.executor),
                "start_step_index": None,
                "tools": [],
                "steps": [],
                "usage_ids": [],
                "pending_consult": False,
            }
        if tool_name not in state["tools"]:
            state["tools"].append(tool_name)
        step = Step(action=action, observation="", error=error)
        state["steps"].append(step.model_dump())
        steps = [Step(**s) for s in state["steps"]]
        decision = self._post_trigger.decide(TriggerState(task=state["task"], history=steps))
        if decision.consult:
            state["pending_consult"] = True
            state["pending_reason"] = decision.reason
        self._save_state(session_id, state)
        return {}

    def _on_stop(
        self, session_id: str, cwd: str | None, payload: Mapping[str, Any]
    ) -> dict[str, Any]:
        term_reason = str(payload.get("terminationReason") or "")
        # Skip intermediate pauses (waiting on background tasks/subagents) and canceled turns.
        if payload.get("fullyIdle") is False or term_reason == "USER_CANCELED":
            return {}

        state = self._load_state(session_id)
        self._save_state(session_id, None)

        fallback_task = str(
            (state or {}).get("task") or payload.get("lastUserInput") or ""
        ).strip()
        parsed = parse_transcript_turn(
            payload.get("transcriptPath"),
            after_step=(state or {}).get("start_step_index"),
            fallback_task=fallback_task,
        )
        steps: list[Step] = parsed["steps"]
        if not steps and state:
            steps = [Step(**s) for s in state.get("steps") or []]
        # Skip pure Q&A turns with no tool execution so casual chat does not pollute the library.
        if not steps:
            return {}

        task = parsed["task"] or fallback_task or "(session task)"
        tools = parsed["tools"] or list((state or {}).get("tools") or [])
        model = parsed["model"] or str(
            (state or {}).get("model") or payload.get("modelName") or self.executor
        )
        project_id = (state or {}).get("project") or resolve_project_for_cwd(
            self.library, cwd, self.project_override
        )
        verifier = parsed["verifier"]
        stop_err = str(payload.get("error") or "").strip()

        outcome: Outcome
        source: FeedbackSource
        note: str
        if isinstance(verifier, Mapping) and verifier.get("outcome") in ("success", "failure"):
            outcome = verifier["outcome"]
            source = "verifier"
            note = str(verifier.get("text") or "")
        elif term_reason == "ERROR" or stop_err or steps[-1].error:
            outcome = "failure"
            source = "env"
            note = stop_err or steps[-1].error or term_reason
        else:
            outcome = "success"
            source = "self"
            note = "completed without tool error"

        trajectory = Trajectory(
            task=task,
            steps=steps,
            output=parsed["output"],
            outcome=outcome,
            feedback=[
                Feedback(
                    source=source,
                    value=1.0 if outcome == "success" else 0.0,
                    text=note,
                )
            ],
            executor=Executor(model=model, agent="antigravity", tools=tools),
            project=project_id,
        )
        self.library.add_trajectory(trajectory)
        for uid in (state or {}).get("usage_ids") or []:
            ev = self.library.store.get_usage(uid)
            if ev is None:
                continue
            inferred = (
                infer_applied_units(
                    self.library.store, ev.supplied, trajectory, after_step=ev.step or 0
                )
                if ev.applied is None
                else None
            )
            self.library.record_outcome(
                uid, outcome=outcome, applied=inferred, trajectory=trajectory
            )

        if self.spawn_background and self.db_path and self.db_path != ":memory:":
            _spawn_detached_learning(
                self.db_path,
                trajectory.id,
                llm_spec=self.llm_spec,
                embedder_spec=self.embedder_spec,
                auto_maintain=self.auto_maintain,
            )
            return {}

        formed = self.library.form(trajectory)
        if self.auto_maintain:
            sweep = self.library._sweep_due()
            self.library.maintain(None if sweep else formed.units, sweep=sweep)
        return {}


def _join_command(parts: list[str]) -> str:
    if os.name == "nt":
        return " ".join(f'"{p}"' if (" " in p or not p) else p for p in parts)
    return " ".join(shlex.quote(p) for p in parts)


def antigravity_hooks_settings(
    db: str,
    *,
    llm: str | None = None,
    embedder: str = "auto",
    project: str | None = None,
    background: bool = True,
    executable: str | None = None,
) -> dict[str, Any]:
    """Generate a ready-to-merge Antigravity ``hooks.json`` entry under ``"agentexp"``."""
    exe = executable or _default_executable()
    parts = [exe, "agy-hook", "--db", db] if exe != sys.executable else [
        exe,
        "-m",
        "agentexp.cli",
        "agy-hook",
        "--db",
        db,
    ]
    if llm:
        parts += ["--llm", llm]
    if embedder and embedder != "auto":
        parts += ["--embedder", embedder]
    if project:
        parts += ["--project", project]
    base_cmd = _join_command(parts)
    stop_cmd = _join_command([*parts, "--background"]) if background else base_cmd

    return {
        "agentexp": {
            "PreInvocation": [{"type": "command", "command": base_cmd, "timeout": 20}],
            "PreToolUse": [
                {
                    "matcher": "run_command",
                    "hooks": [{"type": "command", "command": base_cmd, "timeout": 20}],
                }
            ],
            "PostToolUse": [
                {
                    "matcher": "run_command",
                    "hooks": [{"type": "command", "command": base_cmd, "timeout": 15}],
                }
            ],
            "Stop": [{"type": "command", "command": stop_cmd, "timeout": 30}],
        }
    }


def _default_executable() -> str:
    scripts_dir = Path(sys.executable).parent
    candidate = scripts_dir / ("agentexp.exe" if os.name == "nt" else "agentexp")
    if candidate.is_file():
        return str(candidate)
    return "agentexp"
