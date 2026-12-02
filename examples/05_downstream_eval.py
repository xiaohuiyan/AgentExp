"""Downstream evaluation (survey sections 7.4 and 7.5), offline.

A toy agent solves an import failure when the library supplies guidance for it, and solves
tasks marked [easy] on its own; a real agent would call a model and tools instead. The script
asks the three questions in order:

1. fixed experience reuse: does a frozen library help, against a control with two attempts?
2. along a stream: does an updating copy pull ahead of a copy frozen at the start?
3. at frozen checkpoints: what does each configuration solve on held-out tasks, and what did
   it acquire, retain, or lose since the last checkpoint?

    uv run python examples/05_downstream_eval.py
"""

from __future__ import annotations

from agentexp import ExperienceLibrary, Step, Trajectory
from agentexp.evaluation import EvalTask, checkpoint_audit, compare_access, stream_comparison

ERROR = "ModuleNotFoundError: No module named 'requests'"


def agent(task: EvalTask, library: ExperienceLibrary | None) -> Trajectory:
    """Reads experience only; the protocols do the learning, after scoring."""
    first = Step(action="run: pytest", observation=ERROR, error=ERROR)
    guided = library is not None and not library.utilize(task.task, [first]).is_empty()
    ok = guided or "[easy]" in task.task
    steps = [first]
    if ok:
        steps += [
            Step(action="read: requirements.txt", observation="requests==2.32.3"),
            Step(action="run: pip install -r requirements.txt", observation="installed"),
            Step(action="run: pytest", observation="12 passed"),
        ]
    return Trajectory(task=task.task, steps=steps, outcome="success" if ok else "failure")


def tasks(*names: str) -> list[EvalTask]:
    """``name+`` marks an easy task."""
    return [
        EvalTask(
            f"Make the failing tests of {n.strip('+')} pass" + (" [easy]" if "+" in n else ""),
            family="python-test-repair",
            id=n.strip("+"),
        )
        for n in names
    ]


def main() -> None:
    library = ExperienceLibrary.open(":memory:", sweep_every=1)  # empty start for 2 and 3
    # For 1, a library that learned from one easy episode holds experience for the hard ones.
    seeded = library.fork()
    seeded.form(agent(tasks("seed+")[0], None))
    seeded.maintain()

    print("1. Fixed experience reuse (frozen library vs. no library, control gets 2 tries)")
    access = compare_access(agent, seeded, tasks("shop", "billing", "docs+"), baseline_attempts=2)
    print(f"   success {access.success.a:.2f} vs {access.success.b:.2f}; "
          f"difference {access.success.difference:+.2f}")
    print(f"   transitions: {access.transitions.model_dump()}")
    print(f"   consultation cost: {access.cost_with.embed_calls} embedding calls; "
          f"preparation {access.preparation.seconds * 1000:.1f} ms")

    print("\n2. Updating vs. frozen along a stream (starting empty)")
    stream = stream_comparison(agent, library, tasks("a+", "b", "c", "d"), window=2)
    for w in stream.windows:
        print(f"   window {w.index}: updating {w.rates['updating']:.2f}, "
              f"frozen {w.rates['frozen']:.2f}, admitted units {w.state.units.get('admitted', 0)}")
    print(f"   regressions: {stream.regressions or 'none'}")

    print("\n3. Frozen-checkpoint audit on held-out tasks")
    audit = checkpoint_audit(
        agent, library, tasks("a+", "b"), tasks("held-out-1", "held-out-2"), checkpoints=[0, 1, 2]
    )
    for c in audit.checkpoints:
        print(f"   {c.config:<18} after {c.after}: success {c.success:.2f}, "
              f"acquired {c.acquired}, regressed {c.regressed}")


if __name__ == "__main__":
    main()
