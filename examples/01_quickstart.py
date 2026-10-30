"""Quickstart on the survey's running example. Runs offline: no API key needed.

An agent's tests fail at import time; it traces the failure to a declared dependency missing
from the active environment, installs it, and reruns the tests. Later, a different agent
hits a similar failure in a read-only environment.

    uv run python examples/01_quickstart.py
"""

import tempfile
from pathlib import Path

from agentexp import Context, ExperienceLibrary, Feedback, Step, Trajectory

repair = Trajectory(
    task="Make the failing test suite of the shop-api project pass",
    steps=[
        Step(
            action="run: pytest",
            observation="ImportError while importing test module tests/test_cart.py\n"
            "ModuleNotFoundError: No module named 'requests'",
            error="ModuleNotFoundError: No module named 'requests'",
        ),
        Step(action="read: requirements.txt", observation="requests==2.32.3\nflask==3.0.3"),
        Step(action="run: pip show requests", observation="WARNING: Package(s) not found"),
        Step(
            action="run: pip install -r requirements.txt",
            observation="Successfully installed requests-2.32.3",
        ),
        Step(action="run: pytest", observation="12 passed in 0.84s"),
    ],
    outcome="success",
    feedback=[Feedback(source="verifier", value=1.0, text="12 passed")],
    task_family="python-test-repair",
)

with tempfile.TemporaryDirectory() as tmp, ExperienceLibrary.open(Path(tmp) / "exp.db") as lib:
    # Formation proposes candidates; nothing is supplied to agents yet.
    result = lib.form(repair)
    print(f"Formation: {len(result.units)} candidates")
    for unit in result.units:
        print(f"  {unit.form:<10} {unit.guidance_text().splitlines()[0][:80]}")

    # Maintenance decides what to admit, and records why.
    plan = lib.maintain()
    print(f"\nMaintenance: {plan.summary()}")

    # Utilization: a new import failure, for an agent that may not modify the environment.
    history = [
        Step(
            action="run: pytest",
            observation="ModuleNotFoundError: No module named 'yaml'",
            error="ModuleNotFoundError: No module named 'yaml'",
        )
    ]
    context = Context(permissions=["read_env"], executor="claude-sonnet-5-5")
    guidance = lib.utilize("Make the failing tests of the inventory service pass", history, context)
    print(f"\nUtilization ({guidance.decision}):\n{guidance.render()}")

    # Report what the agent actually followed; only applied units count toward utility.
    lib.record_outcome(guidance.usage_id, outcome="success", applied=guidance.unit_ids()[:1])
    print(f"\nUtility of the applied unit: {lib.utility(guidance.unit_ids()[0]).mean:.2f}")
    print(f"Library: {lib.stats()}")
