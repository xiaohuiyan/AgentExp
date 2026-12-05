"""End-to-end multi-step ReAct agent closed-loop benchmark. Runs offline: no API key needed.

A ``ReActAgent`` wired through ``ExperienceHarness`` works on a stream of simulated Python
repositories whose tests fail at import time:
- Without experience (and tight step budget), an unguided agent wastes turns inspecting and
  editing application code before running out of steps;
- One seed recovery episode forms corrective and procedural experience automatically;
- Across the downstream ``stream_comparison`` task stream, the updating agent consults on
  ``ErrorTrigger``, applies ``install_deps``, attributes usage automatically, and outperforms
  the frozen empty baseline.

    uv run python examples/06_react_harness_closed_loop.py
"""

from __future__ import annotations

import json
import threading

from agentexp import ExperienceLibrary
from agentexp.evaluation import EvalTask, stream_comparison
from agentexp.integrations import ReActAgent
from agentexp.llm.base import ScriptedLLM


class SandboxRepo:
    """Tiny simulated repository with a missing declared dependency."""

    def __init__(self, package: str, *, easy: bool = False) -> None:
        self.package = package
        self.installed = easy
        self.code_broken = False

    def tools(self) -> dict[str, object]:
        def run_tests() -> str:
            if self.code_broken:
                return f"NameError: name {self.package!r} is not defined"
            if not self.installed:
                return f"ModuleNotFoundError: No module named {self.package!r}"
            return "8 passed in 0.12s"

        def read_manifest() -> str:
            return f"{self.package}==1.0.0\npytest==9.0.0"

        def install_deps() -> str:
            self.installed = True
            return f"Successfully installed {self.package}-1.0.0"

        def edit_code(patch: str = "try/except import") -> str:
            self.code_broken = True
            return f"Applied {patch}"

        return {
            "run_tests": run_tests,
            "read_manifest": read_manifest,
            "install_deps": install_deps,
            "edit_code": edit_code,
        }


def make_policy_llm(*, explore_seed: bool = False) -> ScriptedLLM:
    """Deterministic multi-step ReAct policy:
    - Always runs tests first.
    - When situated guidance mentions ``install_deps`` (or ``explore_seed=True``), inspects the
      manifest, installs dependencies, and reruns ``run_tests`` to confirm.
    - Without guidance, tries editing code first and fails verification."""
    local = threading.local()

    def decide(prompt: str) -> str:
        system = getattr(local, "system", "") or ""
        guided = (
            "Experience from earlier tasks" in prompt
            or "Experience from earlier tasks" in system
            or explore_seed
        )
        if "] action: run_tests" not in prompt:
            return json.dumps({"thought": "Run test suite first.", "tool": "run_tests", "args": {}})
        if "] observation: 8 passed" in prompt:
            return json.dumps({"thought": "All tests pass.", "answer": "Fixed failing suite."})
        if guided:
            if "] action: read_manifest" not in prompt:
                return json.dumps(
                    {"thought": "Check declared dependencies.", "tool": "read_manifest", "args": {}}
                )
            if "] action: install_deps" not in prompt:
                return json.dumps(
                    {"thought": "Install missing dependency.", "tool": "install_deps", "args": {}}
                )
            return json.dumps(
                {"thought": "Confirm fix by rerunning tests.", "tool": "run_tests", "args": {}}
            )
        if "] action: edit_code" not in prompt:
            return json.dumps(
                {
                    "thought": "Try wrapping import in code.",
                    "tool": "edit_code",
                    "args": {"patch": "wrap import"},
                }
            )
        return json.dumps({"thought": "Rerun tests.", "tool": "run_tests", "args": {}})

    class SystemAwareLLM(ScriptedLLM):
        def complete(self, prompt: str, *, system: str | None = None, max_tokens: int | None = None):
            local.system = system
            return super().complete(prompt, system=system, max_tokens=max_tokens)

    return SystemAwareLLM(decide, name="scripted-react")


def main() -> None:
    repos: dict[str, SandboxRepo] = {}

    def make_task(name: str, package: str, *, easy: bool = False) -> EvalTask:
        return EvalTask(
            task=f"Make the failing test suite of {name} pass",
            family="python-test-repair",
            id=name,
            verify=lambda traj: any("8 passed" in s.observation for s in traj.steps),
        )

    packages = {"seed": "requests", "cart": "yaml", "billing": "stripe", "auth": "jwt"}

    def tools_for(eval_task: EvalTask):
        repo = SandboxRepo(packages.get(eval_task.id, "pkg"))
        repos[eval_task.id] = repo
        return repo.tools()

    with ExperienceLibrary.open(":memory:", sweep_every=2) as lib:
        # 1. Run one exploratory multi-step episode that discovers the repair in closed_loop mode.
        seed_repo = SandboxRepo("requests")
        explorer = ReActAgent(make_policy_llm(explore_seed=True), seed_repo.tools(), max_steps=6)
        seed_traj = explorer.run(
            "Make the failing test suite of seed-service pass",
            library=lib,
            mode="closed_loop",
            task_family="python-test-repair",
            verify=lambda steps, _: (
                any("8 passed" in s.observation for s in steps),
                "pytest suite green",
            ),
        )
        print(
            f"Seed episode: outcome={seed_traj.outcome}, steps={len(seed_traj.steps)}, "
            f"admitted_units={len(lib.units(status='admitted'))}"
        )

        # 2. Evaluate a regular ReActAgent (explore_seed=False) with vs without experience.
        worker = ReActAgent(make_policy_llm(explore_seed=False), {}, max_steps=5)
        eval_fn = worker.as_eval_agent(tools_factory=tools_for)

        empty = ExperienceLibrary.open(":memory:", sweep_every=1)
        # Task 1 succeeds on an easy repo; Task 2 uses seeded library vs empty control.
        tasks = [
            make_task("cart", "yaml"),
            make_task("billing", "stripe"),
            make_task("auth", "jwt"),
        ]
        report = stream_comparison(eval_fn, lib, tasks, window=3, no_experience=True)
        by_cond: dict[str, list[bool]] = {}
        for r in report.runs:
            by_cond.setdefault(r.condition, []).append(r.success)
        for cond, outcomes in by_cond.items():
            rate = sum(outcomes) / len(outcomes)
            print(f"Condition {cond:<10}: {sum(outcomes)}/{len(outcomes)} ({rate:.0%})")
        empty.close()


if __name__ == "__main__":
    main()
