"""Regression tests for Phase 0 + Phase 1 lifecycle and storage hardening."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest
from helpers import EMBEDDER, admit
from typer.testing import CliRunner

from agentexp import Context, ExperienceLibrary, Step, Trajectory
from agentexp.cli import app
from agentexp.formation import (
    CorrectiveFormer,
    FormationContext,
    PrecedentFormer,
    ProcedureFormer,
    ReflectiveLessonFormer,
    default_formers,
)
from agentexp.llm.base import ScriptedLLM, complete_json
from agentexp.maintenance import Maintainer
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Procedure,
    Relation,
    UsageEvent,
)
from agentexp.store import IndexKey, SQLiteGraphStore
from agentexp.utilization import DirectUse, Judge, Query, Retriever, Selector, utility_gain


def test_trajectory_render_includes_step_error_even_when_observation_is_clipped():
    long_obs = "Traceback line\n" * 80
    traj = Trajectory(
        task="Run app",
        steps=[Step(action="python app.py", observation=long_obs, error="ImportError: missing x")],
        outcome="failure",
    )
    rendered = traj.render(max_chars=120)
    assert "[0] error: ImportError: missing x" in rendered


def test_extract_json_handles_nested_markdown_code_fences_with_braces():
    from pydantic import BaseModel

    class Out(BaseModel):
        steps: list[str]

    fenced = (
        "Here is the structured procedure:\n"
        "```json\n"
        '{"steps": ["Run:\\n```bash\\n{ echo ok; }\\n```", "Verify output"]}\n'
        "```\n"
        "Done."
    )
    parsed = complete_json(ScriptedLLM([fenced]), "extract", Out)
    assert parsed is not None
    assert "{ echo ok; }" in parsed.steps[0]
    assert parsed.steps[1] == "Verify output"


def test_sqlite_store_thread_safety_and_cross_connection_vector_cache(tmp_path: Path):
    db_path = tmp_path / "shared.db"
    store_a = SQLiteGraphStore(db_path)
    store_b = SQLiteGraphStore(db_path)
    try:
        u1 = ExperienceUnit(guidance=Lesson(text="a"), conditions=Conditions(when="w"))
        u2 = ExperienceUnit(guidance=Lesson(text="b"), conditions=Conditions(when="w"))
        store_a.put_unit(u1)
        store_a.put_keys(u1.id, [IndexKey(kind="guidance", text="a", vector=[1.0, 0.0])])
        # Warm store_a's vector cache.
        assert store_a.search_vectors([0.0, 1.0], limit=5)[0][0] == u1.id

        # Modify vectors from a second connection (simulating CLI / UI vs MCP process).
        store_b.put_unit(u2)
        store_b.put_keys(u2.id, [IndexKey(kind="guidance", text="b", vector=[0.0, 1.0])])

        hits = store_a.search_vectors([0.0, 1.0], limit=5)
        assert hits[0][0] == u2.id

        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                for j in range(10):
                    u = ExperienceUnit(
                        guidance=Lesson(text=f"item {idx}-{j}"),
                        conditions=Conditions(when="concurrent"),
                    )
                    with store_a.transaction():
                        store_a.put_unit(u)
                        store_a.set_meta(f"worker:{idx}", str(j))
            except BaseException as exc:
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert errors == []
    finally:
        store_a.close()
        store_b.close()


def test_retire_and_merge_remove_ghost_index_keys(store: SQLiteGraphStore, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    for i in range(6):
        retired = admit(
            store,
            ExperienceUnit(
                guidance=Lesson(text=f"Obsolete yaml import workaround {i}."),
                conditions=Conditions(when=f"ModuleNotFoundError yaml case {i}"),
            ),
        )
        Maintainer(store, EMBEDDER).retire(retired.id, "obsolete")
        assert store.keys(retired.id) == []

    active = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text="Install PyYAML from declared dependencies."),
            conditions=Conditions(when="ModuleNotFoundError yaml"),
        ),
    )
    hits = store.search_lexical("ModuleNotFoundError yaml", limit=2)
    assert [uid for uid, _ in hits] == [active.id]


def test_read_only_cli_commands_preserve_active_mechanism(tmp_path: Path, monkeypatch):
    from agentexp import cli

    runner = CliRunner()
    db = str(tmp_path / "exp.db")
    traj_file = tmp_path / "traj.json"
    traj = Trajectory(
        task="Fix import",
        steps=[Step(action="pytest", observation="ok")],
        outcome="success",
    )
    traj_file.write_text(traj.model_dump_json(), encoding="utf-8")

    monkeypatch.setattr(
        cli,
        "_llm",
        lambda spec: ScriptedLLM(lambda p: '{"lessons": [], "name": "", "steps": []}')
        if spec
        else None,
    )
    res = runner.invoke(app, ["ingest", str(traj_file), "--db", db, "--llm", "scripted"])
    assert res.exit_code == 0, res.output

    with ExperienceLibrary.open(db, register_mechanism=False) as lib:
        expected_mech = lib.mechanism.id
        activations_before = len(lib.mechanisms())

    for cmd in (
        ["stats", "--db", db],
        ["list", "--db", db],
        ["search", "import", "--db", db],
        ["projects", "--db", db],
        ["maintain", "--db", db, "--dry-run"],
    ):
        out = runner.invoke(app, cmd)
        assert out.exit_code == 0, out.output

    stats_data = json.loads(runner.invoke(app, ["stats", "--db", db]).output)
    assert stats_data["mechanism"] == expected_mech
    with ExperienceLibrary.open(db, register_mechanism=False) as lib:
        assert len(lib.mechanisms()) == activations_before


def test_scope_weight_is_applied_once_not_squared(store: SQLiteGraphStore):
    text = "Install declared dependencies when inventory tests fail."
    own = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text=text),
            conditions=Conditions(when="inventory tests fail"),
            project="proj_a",
        ),
    )
    general = admit(
        store,
        ExperienceUnit(
            guidance=Lesson(text=text),
            conditions=Conditions(when="inventory tests fail"),
            project=None,
        ),
    )
    pool = Retriever(store, None, project="proj_a").retrieve(Query(task="inventory tests fail"))
    sel = Selector(store, max_units=3, explore_every=0, recency_weight=0).select(
        pool, Context(project="proj_a")
    )
    by_id = {s.unit.id: s.score for s in sel.items}
    # RRF ranks the two identical matches at rank 0 (1/61) and rank 1 (1/62); general is scaled
    # by 0.85 once (not 0.85**2, which would yield ~0.597).
    expected_general = (0.6 * (61 / 62) + 0.2 * 0.5 + 0.2 * 0.5) * 0.85
    assert by_id[own.id] == pytest.approx(0.8)
    assert by_id[general.id] == pytest.approx(expected_general)


def test_default_formers_with_llm_omit_precedent_and_procedure_has_no_heuristic_fallback(
    repair_trajectory: Trajectory,
):
    offline_names = [f.name for f in default_formers(None)]
    llm_names = [f.name for f in default_formers(ScriptedLLM([]))]
    assert "precedent" in offline_names
    assert "precedent" not in llm_names

    # Empty workflow or invalid LLM output must not fall back to copying literal trajectory steps.
    empty_llm = ScriptedLLM(['{"name": "", "steps": []}'])
    assert ProcedureFormer(llm=empty_llm).form(repair_trajectory, FormationContext()).units == []
    bad_llm = ScriptedLLM(["not json", "still not json"])
    res = ProcedureFormer(llm=bad_llm).form(repair_trajectory, FormationContext())
    assert res.units == [] and res.errors


def test_delta_aware_formation_injects_existing_units_and_scopes_history(
    repair_trajectory: Trajectory,
):
    prompts: list[str] = []

    def respond(prompt: str) -> str:
        prompts.append(prompt)
        return json.dumps({"lessons": []})

    llm = ScriptedLLM(respond)
    lib = ExperienceLibrary.open(
        ":memory:", llm=llm, formers=[ReflectiveLessonFormer(llm, language="en")]
    )
    proj_a = lib.create_project("proj_a")
    proj_b = lib.create_project("proj_b")
    existing = admit(
        lib.store,
        ExperienceUnit(
            guidance=Lesson(text="Install requirements before editing code."),
            conditions=Conditions(when="pytest fails with ModuleNotFoundError"),
            project=proj_a.id,
        ),
    )
    # Unrelated trajectory in another project with task_family=None must not enter history.
    lib.add_trajectory(
        Trajectory(
            task="Unrelated billing task",
            steps=[Step(action="ls", observation="ok")],
            outcome="failure",
            project=proj_b.id,
        )
    )
    scoped_traj = repair_trajectory.model_copy(
        update={"id": "traj_scoped", "project": proj_a.id, "task_family": None}
    )
    assert lib._comparable_history(scoped_traj) == []
    lib.form(scoped_traj)
    assert prompts and existing.guidance.text in prompts[0]
    assert "Existing experience already retained" in prompts[0]


def test_corrective_former_matches_flag_varied_reruns_and_picks_modifying_step():
    traj = Trajectory(
        task="Fix failing unit test",
        steps=[
            Step(
                action='bash({"cmd": "pytest tests/test_auth.py"})',
                observation="AssertionError",
                error="AssertionError: expected 200 got 401",
            ),
            Step(action='edit_file({"path": "auth.py"})', observation="updated token header"),
            Step(action='bash({"cmd": "git status"})', observation="modified: auth.py"),
            Step(action='bash({"cmd": "pytest -q tests/test_auth.py"})', observation="1 passed"),
        ],
        outcome="success",
    )
    res = CorrectiveFormer(language="en").form(traj, FormationContext())
    fix = next(u for u in res.units if "corrective" in u.types)
    assert 'edit_file({"path": "auth.py"})' in fix.guidance_text()


def test_utility_gain_prevents_simpsons_paradox_on_unset_family_and_error_triggers(
    store: SQLiteGraphStore,
):
    # 1. Unset task_family: unrelated episodes that never retrieved u1 are excluded.
    for i in range(15):
        store.put_usage(
            UsageEvent(
                task=f"easy unrelated {i}",
                retrieved=[],
                supplied=[],
                applied=[],
                outcome="success",
            )
        )
    for i in range(6):
        store.put_usage(
            UsageEvent(
                task=f"comparable applied {i}",
                retrieved=["u1"],
                supplied=["u1"],
                applied=["u1"],
                outcome="success" if i < 4 else "failure",
            )
        )
        store.put_usage(
            UsageEvent(
                task=f"comparable explored {i}",
                retrieved=["u1"],
                supplied=[],
                applied=[],
                outcome="success" if i < 1 else "failure",
            )
        )
    gain_unscoped = utility_gain(store, "u1")
    assert gain_unscoped.applied == 6 and gain_unscoped.baseline == 6
    assert gain_unscoped.gain is not None and gain_unscoped.gain > 0.3

    # 2. Declared family with ErrorTrigger: smooth task_start runs do not penalize error recovery.
    for i in range(20):
        store.put_usage(
            UsageEvent(
                task=f"smooth {i}",
                task_family="coding",
                trigger="task_start: task start",
                outcome="success",
            )
        )
    for i in range(8):
        store.put_usage(
            UsageEvent(
                task=f"errored with u_err {i}",
                task_family="coding",
                trigger="error: ModuleNotFoundError",
                retrieved=["u_err"],
                supplied=["u_err"],
                applied=["u_err"],
                outcome="success" if i < 6 else "failure",
            )
        )
        store.put_usage(
            UsageEvent(
                task=f"errored without u_err {i}",
                task_family="coding",
                trigger="error: ModuleNotFoundError",
                retrieved=["u_err"],
                outcome="success" if i < 2 else "failure",
            )
        )
    gain_err = utility_gain(store, "u_err")
    assert gain_err.applied == 8 and gain_err.baseline == 8
    assert gain_err.gain is not None and gain_err.gain > 0.3


def test_bm25_dedup_paraphrased_when_and_procedure_refinement_and_region():
    lib = ExperienceLibrary.open(":memory:")
    t1 = lib.add_trajectory(
        Trajectory(
            task="t1",
            steps=[Step(action="a", observation="1"), Step(action="b", observation="2")],
            outcome="success",
            task_family="ops",
        )
    )
    t2 = lib.add_trajectory(
        Trajectory(
            task="t2",
            steps=[Step(action="a", observation="1"), Step(action="b", observation="2")],
            outcome="success",
            task_family="ops",
        )
    )
    u1 = ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies in pyproject.toml before installing."),
        conditions=Conditions(when="when Python pytest tests fail at import time"),
        evidence=[EvidenceRef(trajectory_id=t1.id, step_span=(0, 1))],
    )
    u2 = ExperienceUnit(
        guidance=Lesson(text="Check declared dependencies in pyproject.toml before installing"),
        conditions=Conditions(when="Python pytest tests fail at import time"),
        evidence=[EvidenceRef(trajectory_id=t2.id, step_span=(0, 1))],
    )
    lib.store.put_unit(u1, operation="propose")
    lib.maintain([u1], sweep=False)
    lib.store.put_unit(u2, operation="propose")
    plan = lib.maintain([u2], sweep=False)
    assert [(d.operation, d.target_id) for d in plan.decisions] == [("absorb", u1.id)]

    # Procedure step refinement on failure.
    proc = ExperienceUnit(
        guidance=Procedure(
            name="deploy_service",
            description="Deploy the service.",
            steps=["git push", "check health"],
        ),
        conditions=Conditions(when="deploying service"),
        evidence=[EvidenceRef(trajectory_id=t1.id, step_span=(0, 1))],
    )
    lib.store.put_unit(proc, operation="propose")
    lib.maintain([proc], sweep=False)
    failed_traj = lib.add_trajectory(
        Trajectory(
            task="deploying service",
            steps=[Step(action="git push", error="migrations pending")],
            outcome="failure",
        )
    )
    ev = UsageEvent(
        task="deploying service",
        supplied=[proc.id],
        applied=[proc.id],
        outcome="failure",
        trajectory_id=failed_traj.id,
    )
    lib.store.put_usage(ev)
    refine_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "verdict": "contradicts",
                    "reason": "migrations must run before push",
                    "revised_steps": ["run migrations", "git push", "check health"],
                    "span": [0, 0],
                }
            )
        ]
    )
    r_plan = Maintainer(lib.store, None, llm=refine_llm).maintain([], sweep=False)
    assert any(d.operation == "refine" and d.unit_id == proc.id for d in r_plan.decisions)
    updated_proc = lib.get(proc.id)
    assert isinstance(updated_proc.guidance, Procedure)
    assert updated_proc.guidance.steps[0] == "run migrations"

    # Region consolidation of procedures keeps procedural form.
    p2 = ExperienceUnit(
        guidance=Procedure(
            name="deploy_service_staging",
            description="Deploy to staging.",
            steps=["run migrations", "git push staging"],
        ),
        conditions=Conditions(when="deploying service"),
        evidence=[EvidenceRef(trajectory_id=t2.id, step_span=(0, 1))],
        task_family="ops",
        status="admitted",
    )
    lib.store.put_unit(p2)
    from agentexp.organization import index_unit

    index_unit(lib.store, None, p2)
    lib.store.add_relation(Relation(type="variant_of", src=proc.id, dst=p2.id))
    lib.store.put_usage(
        UsageEvent(
            task="deploying service to staging",
            supplied=[p2.id],
            applied=[p2.id],
            outcome="success",
        )
    )
    region_llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "units": [
                        {
                            "form": "procedure",
                            "title": "Deploy service with migrations",
                            "name": "deploy_with_migrations",
                            "text": "Run migrations then push.",
                            "steps": ["run migrations", "push target", "check health"],
                            "params": {"target": "branch or remote"},
                            "when": "deploying service",
                            "conditions": [],
                        }
                    ],
                    "conditions": [],
                    "sources": {proc.id: [0], p2.id: [0]},
                }
            )
        ]
    )
    c_plan = Maintainer(lib.store, None, llm=region_llm).consolidate_region([proc.id, p2.id])
    assert [d.operation for d in c_plan.decisions] == ["consolidate_region"]
    new_units = [
        u for u in lib.units(status="admitted") if u.formed_by == "region_consolidation"
    ]
    assert len(new_units) == 1 and isinstance(new_units[0].guidance, Procedure)
    assert new_units[0].guidance.params == {"target": "branch or remote"}


def test_precedent_expands_steps_and_judge_keeps_promoted_reasoning(
    store: SQLiteGraphStore, repair_trajectory: Trajectory
):
    store.put_trajectory(repair_trajectory)
    prec_unit = PrecedentFormer(language="en").form(repair_trajectory, FormationContext()).units[0]
    prec_unit = admit(store, prec_unit)
    pool = Retriever(store, EMBEDDER).retrieve(
        Query(task="Make the failing test suite of the shop-api project pass")
    )
    sel = Selector(store).select(pool, Context())
    rendered = DirectUse().adapt(sel, Query(task="shop-api"), Context()).render()
    assert "Observed segment:" in rendered
    assert "pip install -r requirements.txt" in rendered

    # Judge(adapt=False) rejects #1 and promotes #2, which must retain its decision reasoning.
    store2 = SQLiteGraphStore(":memory:")
    u_false_pos = admit(
        store2,
        ExperienceUnit(
            guidance=Lesson(
                text="Restart the container daemon.",
                analysis="Daemon hung.",
                reasoning="Only when systemd socket is dead.",
            ),
            conditions=Conditions(when="yaml import error in container"),
        ),
    )
    u_true_fit = admit(
        store2,
        ExperienceUnit(
            guidance=Lesson(
                text="Install declared PyYAML dependency.",
                analysis="Missing package.",
                reasoning="Check requirements.txt vs pip list before touching code.",
            ),
            conditions=Conditions(when="yaml import error"),
        ),
    )
    candidates = [
        Retriever(store2, EMBEDDER)
        .retrieve(Query(task="yaml import error in container"))[0],
    ]
    all_cands = Retriever(store2, EMBEDDER).retrieve(Query(task="yaml import error in container"))
    assert [c.unit.id for c in all_cands[:2]] == [u_false_pos.id, u_true_fit.id]
    judge = Judge(ScriptedLLM(['{"selected": [{"ref": "E2"}]}']), adapt=False)
    judged_sel = Selector(store2, reasoning_units=1, judge=judge, recency_weight=0).select(
        all_cands, Context(), Query(task="yaml import error")
    )
    assert [s.unit.id for s in judged_sel.items] == [u_true_fit.id]
    assert "How to decide: Check requirements.txt" in judged_sel.items[0].text
    assert not judged_sel.items[0].condensed
    del candidates
    store2.close()
