import json

import pytest

from agentexp.formation import (
    ContrastiveLessonFormer,
    CorrectiveFormer,
    FormationContext,
    PrecedentFormer,
    ProcedureFormer,
    ReflectiveLessonFormer,
    check_candidate,
    form,
    link_implementations,
)
from agentexp.llm import ScriptedLLM
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Feedback,
    Lesson,
    Precedent,
    Procedure,
    Step,
    Trajectory,
)


def test_precedent_former_keeps_the_diagnostic_segment(repair_trajectory: Trajectory):
    result = PrecedentFormer().form(repair_trajectory, FormationContext())
    [unit] = result.units
    assert isinstance(unit.guidance, Precedent)
    assert unit.guidance.trajectory_id == repair_trajectory.id
    assert unit.guidance.step_span == (0, 4)
    assert unit.types == ["success"]
    assert unit.evidence[0].trajectory_id == repair_trajectory.id
    assert "ModuleNotFoundError" in unit.conditions.when
    assert unit.status == "candidate"


def test_precedent_former_skips_unknown_outcomes(repair_trajectory: Trajectory):
    unknown = repair_trajectory.model_copy(update={"outcome": "unknown"})
    assert PrecedentFormer().form(unknown, FormationContext()).units == []


def test_corrective_former_links_failure_to_observed_fix(repair_trajectory: Trajectory):
    result = CorrectiveFormer().form(repair_trajectory, FormationContext())
    failure, fix = result.units
    assert failure.types == ["failure"] and fix.types == ["corrective"]
    assert isinstance(fix.guidance, Lesson)
    assert "pip install -r requirements.txt" in fix.guidance.text
    assert fix.evidence[0].step_span == (0, 4)
    [rel] = result.relations
    assert (rel.type, rel.src, rel.dst, rel.check) == ("fixed_by", failure.id, fix.id, "observed")
    assert "<value>" in fix.conditions.when  # error specifics are normalized


def test_corrective_former_with_a_model_asks_for_analysis_and_decision_guide(
    repair_trajectory: Trajectory,
):
    reply = {
        "text": "On ModuleNotFoundError, install the declared dependencies and rerun.",
        "when": "a Python import fails for a declared package",
        "analysis": "The package is declared but not installed in the active environment.",
        "decision_guide": "Check requirements.txt before editing code; installing declared packages fixes missing imports directly.",
    }
    llm = ScriptedLLM(lambda prompt: json.dumps(reply))
    result = CorrectiveFormer(llm).form(repair_trajectory, FormationContext())
    [fix] = [u for u in result.units if u.form == "semantic"]
    assert fix.guidance.analysis.startswith("The package is declared")
    assert fix.guidance.decision_guide.startswith("Check requirements.txt")
    system = llm.calls[0].system or ""
    assert '"analysis"' in system and '"decision_guide"' in system


def test_corrective_former_gives_no_lesson_when_the_model_answers_malformed(
    repair_trajectory: Trajectory,
):
    result = CorrectiveFormer(ScriptedLLM(lambda prompt: "not json")).form(
        repair_trajectory, FormationContext()
    )
    # No rule-based fallback once a model is configured: malformed output yields nothing.
    assert result.units == [] and result.relations == []


def test_corrective_former_needs_an_error(repair_trajectory: Trajectory):
    clean = repair_trajectory.model_copy(update={"steps": repair_trajectory.steps[1:]})
    assert CorrectiveFormer().form(clean, FormationContext()).units == []


def test_procedure_former_extracts_steps_from_success(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    [unit] = ProcedureFormer().form(repair_trajectory, FormationContext()).units
    assert isinstance(unit.guidance, Procedure)
    assert unit.guidance.steps[-1] == "run: pytest"
    assert "run: pip install -r requirements.txt" in unit.guidance.steps
    assert ProcedureFormer().form(failed_attempt, FormationContext()).units == []


def test_procedure_former_uses_llm_to_parameterize(repair_trajectory: Trajectory):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "name": "restore_missing_dependency",
                    "description": "Restore a declared dependency missing from the active environment.",
                    "steps": [
                        "Read the import error for {module}",
                        "Check that {module} is declared",
                        "Install declared dependencies",
                        "Rerun the tests",
                    ],
                    "params": {"module": "the module named in the import error"},
                    "preconditions": ["the module is declared in requirements.txt"],
                    "termination": "the import check passes",
                    "analysis": "A declared dependency is missing from the active environment.",
                    "decision_guide": "Confirm the module is declared before installing so you avoid ad-hoc installs.",
                    "when": "tests fail at import time with a missing declared module",
                    "conditions": [
                        {
                            "kind": "permission",
                            "statement": "may modify the environment",
                            "essential": True,
                            "key": "permission:write_env",
                        }
                    ],
                    "evidence_span": [0, 4],
                }
            )
        ]
    )
    [unit] = ProcedureFormer(llm=llm).form(repair_trajectory, FormationContext()).units
    assert unit.guidance.name == "restore_missing_dependency"
    assert unit.guidance.params == {"module": "the module named in the import error"}
    assert unit.conditions.items[0].key == "permission:write_env"
    assert unit.evidence[0].step_span == (0, 4)
    assert unit.evidence[0].derived  # parameterized content is derived, not observed
    system = llm.calls[0].system or ""
    assert '"decision_guide"' in system
    assert "For procedures only" in system
    assert 'Normalize each "goal"' in system
    assert unit.guidance.analysis.startswith("A declared dependency")
    assert unit.guidance.decision_guide.startswith("Confirm the module")


def test_procedure_goal_backfill_separates_task_and_workflow():
    from agentexp.library import synthesize_goals

    unit = ExperienceUnit(
        guidance=Procedure(
            name="split_v1",
            description="Hash records before splitting.",
            analysis="Repeated rows leak into evaluation.",
        ),
        conditions=Conditions(when="Choose a training and evaluation split."),
    )
    lesson = ExperienceUnit(
        guidance=Lesson(text="Check input types."), conditions=Conditions(when="Parsing input.")
    )
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "items": [
                        {
                            "ref": "U1",
                            "proposed_answer": "Hash records",
                            "goal": "Prevent data leakage",
                        }
                    ]
                }
            ),
            json.dumps({"items": [{"ref": "U1", "goal": "Validate input"}]}),
        ]
    )
    goals, _ = synthesize_goals(llm, [unit, lesson], batch_size=1, max_concurrency=1)
    assert goals == {unit.id: "Prevent data leakage", lesson.id: "Validate input"}
    proc, semantic = llm.calls
    for call in (proc, semantic):
        assert (call.system or "").count('Normalize each "goal"') == 1
        assert "specific task object + decision or operation" in call.system
        assert "proposed_answer" in call.system
    assert "For procedures only" in proc.system
    assert unit.conditions.when in proc.prompt
    assert "Repeated rows leak" in proc.prompt
    assert "Proposed workflow (exclude its choices): Hash records" in proc.prompt
    assert "split_v1" not in proc.prompt
    assert "For procedures only" not in semantic.system
    assert "Check input types." in semantic.prompt


def test_reflective_former_maps_llm_lessons(repair_trajectory: Trajectory):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "lessons": [
                        {
                            "goal": "Diagnose test import failures",
                            "text": "Check declared dependencies and the active environment before changing application logic.",
                            "analysis": "An import failure usually means a declared package is not installed.",
                            "decision_guide": "Editing code cannot fix a missing package; check the environment first.",
                            "when": "tests fail during import in a comparable setup",
                            "conditions": [
                                {
                                    "kind": "permission",
                                    "statement": "can inspect the environment",
                                    "key": "permission:read_env",
                                }
                            ],
                            "evidence_spans": [[0, 2]],
                            "types": ["success"],
                        },
                        {
                            "goal": "Invalid span test",
                            "text": "A lesson that cites a step that does not exist.",
                            "when": "never",
                            "evidence_spans": [[7, 9]],
                        },
                    ]
                }
            )
        ]
    )
    result = form(repair_trajectory, [ReflectiveLessonFormer(llm=llm)])
    [unit] = result.units
    assert unit.guidance.text.startswith("Check declared dependencies")
    assert unit.guidance.analysis.startswith("An import failure")
    assert unit.guidance.decision_guide.startswith("Editing code cannot fix")
    assert unit.guidance_text().splitlines()[1:] == [
        "Why: An import failure usually means a declared package is not installed.",
        "How to decide: Editing code cannot fix a missing package; check the environment first.",
    ]
    system = llm.calls[0].system or ""
    assert '"analysis"' in system and '"decision_guide"' in system
    assert unit.evidence == [
        EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 2), derived=True)
    ]
    assert unit.formed_by == "reflective"
    assert len(result.rejected) == 1 and "step span" in result.rejected[0][1]


def test_contrastive_former_compares_with_an_opposite_outcome(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "lessons": [
                        {
                            "text": "Check the environment before changing application code when imports fail.",
                            "when": "imports fail in a comparable setup",
                            "decision_guide": "The failed run edited code and still failed; check the environment first.",
                            "evidence": [
                                {"trajectory": "A", "span": [0, 3]},
                                {"trajectory": " b", "span": [0, 2]},  # as models write it
                            ],
                        }
                    ]
                }
            )
        ]
    )
    ctx = FormationContext(history=[failed_attempt])
    [unit] = ContrastiveLessonFormer(llm=llm).form(repair_trajectory, ctx).units
    assert unit.types == ["comparative"]
    # Comparing runs can show the alternatives, so decision_guide is asked for and kept.
    assert unit.guidance.decision_guide.startswith("The failed run edited code")
    assert '"decision_guide"' in (llm.calls[0].system or "")
    assert {e.trajectory_id for e in unit.evidence} == {repair_trajectory.id, failed_attempt.id}
    assert ContrastiveLessonFormer(llm=llm).form(repair_trajectory, FormationContext()).units == []


def test_check_candidate_flags_ungrounded_or_unconditioned_units(repair_trajectory: Trajectory):
    trajs = {repair_trajectory.id: repair_trajectory}
    good = ExperienceUnit(
        goal="Resolve Python import failures during testing",
        guidance=Lesson(text="x"),
        conditions=Conditions(when="import failure"),
        evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 1))],
    )
    assert check_candidate(good, trajs) == []
    no_goal = good.model_copy(update={"goal": "  "})
    assert check_candidate(no_goal, trajs) == ["missing target goal"]
    assert check_candidate(no_goal, trajs, require_goal=False) == []
    no_when = good.model_copy(update={"conditions": Conditions(when="  ")})
    assert any("condition" in p for p in check_candidate(no_when, trajs))
    no_evidence = good.model_copy(update={"evidence": []})
    assert any("evidence" in p for p in check_candidate(no_evidence, trajs))
    unknown = good.model_copy(update={"evidence": [EvidenceRef(trajectory_id="traj_missing")]})
    assert any("unknown trajectory" in p for p in check_candidate(unknown, trajs))
    authored = no_evidence.model_copy(update={"origin": "human_authored"})
    assert check_candidate(authored, trajs) == []

    # LLM-derived lessons and procedures must include analysis (why); decision_guide is optional.
    derived_ref = [EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 1), derived=True)]
    missing_analysis = good.model_copy(update={"evidence": derived_ref})
    assert check_candidate(missing_analysis, trajs) == ["missing analysis (why)"]
    only_analysis = missing_analysis.model_copy(
        update={"guidance": Lesson(text="x", analysis="Why it fails.")}
    )
    assert check_candidate(only_analysis, trajs) == []
    complete = missing_analysis.model_copy(
        update={
            "guidance": Lesson(text="x", analysis="Why it fails.", decision_guide="How to decide.")
        }
    )
    assert check_candidate(complete, trajs) == []
    derived_proc = ExperienceUnit(
        goal="Restore dependencies",
        guidance=Procedure(name="p", steps=["a", "b"]),
        conditions=Conditions(when="import failure"),
        evidence=derived_ref,
    )
    assert check_candidate(derived_proc, trajs) == ["missing analysis (why)"]
    # Heuristic (non-derived) and precedent units are not blocked.
    heuristic_proc = derived_proc.model_copy(
        update={"evidence": [EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 1))]}
    )
    assert check_candidate(heuristic_proc, trajs) == []


def test_form_runs_default_heuristic_formers_offline(repair_trajectory: Trajectory):
    result = form(repair_trajectory)
    forms = sorted(u.form for u in result.units)
    assert forms == ["procedural", "semantic", "trajectory", "trajectory"]
    assert all(u.status == "candidate" for u in result.units)
    assert sorted(r.type for r in result.relations) == ["fixed_by", "implemented_by"]


def test_form_links_a_lesson_to_the_procedure_that_carried_it_out(
    repair_trajectory: Trajectory,
):
    result = form(repair_trajectory)
    by_form = {u.form: u for u in result.units}
    [rel] = [r for r in result.relations if r.type == "implemented_by"]
    assert (rel.src, rel.dst, rel.check) == (
        by_form["semantic"].id,
        by_form["procedural"].id,
        "observed",
    )
    assert [e.step_span for e in rel.evidence] == [(0, 4)]


def test_form_does_not_link_a_lesson_outside_the_procedure_span(repair_trajectory: Trajectory):
    llm = ScriptedLLM(
        [
            json.dumps(
                {
                    "goal": "Install declared project dependencies",
                    "name": "install_dependencies",
                    "description": "Install what the project declares.",
                    "steps": ["Install declared dependencies", "Rerun the tests"],
                    "analysis": "Declared dependencies are missing from the active environment.",
                    "decision_guide": "Install declared dependencies before changing code when imports fail.",
                    "when": "declared dependencies are missing",
                    "conditions": [{"kind": "task", "statement": "a Python project"}],
                    "evidence_span": [3, 4],
                }
            )
        ]
    )
    formers = [CorrectiveFormer(), ProcedureFormer(llm=llm)]
    result = form(repair_trajectory, formers)
    assert len(result.units) == 3  # the repair (steps 0-4) is wider than the procedure
    assert [r.type for r in result.relations] == ["fixed_by"]


def test_lessons_citing_other_runs_or_documents_are_not_linked(repair_trajectory: Trajectory):
    t = repair_trajectory
    procedure = ExperienceUnit(
        guidance=Procedure(name="p", steps=["a", "b"]),
        conditions=Conditions(when="w"),
        evidence=[EvidenceRef(trajectory_id=t.id, step_span=(0, 4))],
    )
    here = EvidenceRef(trajectory_id=t.id, step_span=(1, 2))
    compared = ExperienceUnit(
        guidance=Lesson(text="x"),
        conditions=Conditions(when="w"),
        evidence=[here, EvidenceRef(trajectory_id="traj_other", step_span=(0, 1))],
    )
    read = ExperienceUnit(
        guidance=Lesson(text="y"), conditions=Conditions(when="w"), evidence=[here],
        origin="imported",
    )
    own = ExperienceUnit(guidance=Lesson(text="z"), conditions=Conditions(when="w"), evidence=[here])
    links = link_implementations([procedure, compared, read, own], t)
    assert [(r.src, r.dst) for r in links] == [(own.id, procedure.id)]


def test_generalizing_former_waits_for_a_group(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    from agentexp.formation import GeneralizingLessonFormer

    reply = json.dumps(
        {
            "lessons": [
                {
                    "text": "Read the import error before editing code.",
                    "when": "Python tests fail at import time",
                    "evidence": [
                        {"trajectory": "T1", "span": [0, 0]},
                        {"trajectory": "T2", "span": [0, 0]},
                        {"trajectory": "T9", "span": [0, 0]},
                    ],
                }
            ]
        }
    )
    former = GeneralizingLessonFormer(llm=ScriptedLLM([reply]), min_group=2)
    assert former.form(repair_trajectory, FormationContext()).units == []
    [unit] = former.form(repair_trajectory, FormationContext(history=[failed_attempt])).units
    assert [e.trajectory_id for e in unit.evidence] == [repair_trajectory.id, failed_attempt.id]


def test_procedure_verifier_failure_rejects_and_records_evidence(repair_trajectory: Trajectory):
    replay = Trajectory(task="replay", outcome="failure")
    result = form(repair_trajectory, [ProcedureFormer(verifier=lambda unit: replay)])
    assert result.units == []
    unit, reason = result.rejected[0]
    assert "verification" in reason
    assert unit.evidence[-1] == EvidenceRef(trajectory_id=replay.id, role="contradicts")
    assert result.trajectories == [replay]


def test_procedure_verifier_success_adds_supporting_evidence(repair_trajectory: Trajectory):
    replay = Trajectory(task="replay", outcome="success")
    [unit] = form(repair_trajectory, [ProcedureFormer(verifier=lambda unit: replay)]).units
    assert unit.evidence[-1].role == "supports"
    assert unit.reliability.alpha == 2


def test_heuristic_formers_mark_environment_changes(repair_trajectory: Trajectory):
    result = form(repair_trajectory)
    procedure = next(u for u in result.units if u.form == "procedural")
    fix = next(u for u in result.units if u.types == ["corrective"])
    [proc_cond] = [c for c in procedure.conditions.items if c.kind == "permission"]
    assert proc_cond.key == "permission:write_env" and proc_cond.essential
    [fix_cond] = [c for c in fix.conditions.items if c.kind == "permission"]
    assert fix_cond.key == "permission:write_env" and not fix_cond.essential


def test_heuristic_procedure_is_named_after_its_task(repair_trajectory: Trajectory):
    [unit] = ProcedureFormer().form(repair_trajectory, FormationContext()).units
    assert unit.guidance_text().splitlines()[0] == repair_trajectory.task


def test_single_turn_answers_form_a_precedent_of_the_answer_not_a_procedure():
    answer = Trajectory(
        task="Fix the failing import",
        steps=[Step(action="answer", observation="Wrap the import in try/except.")],
        output="Wrap the import in try/except.",
        outcome="failure",
        feedback=[Feedback(source="human", value=0.0, text="hides the missing dependency")],
    )
    succeeded = answer.model_copy(update={"outcome": "success"})
    assert ProcedureFormer().form(succeeded, FormationContext()).units == []
    [unit] = PrecedentFormer().form(answer, FormationContext()).units
    assert "回答：Wrap the import" in unit.guidance.summary
    assert "Steps:" not in unit.guidance.summary
    assert unit.guidance.summary.endswith("反馈：hides the missing dependency")


def test_guidance_without_analysis_renders_as_before():
    assert Lesson(text="Pin it.").model_dump()["analysis"] == ""
    unit = ExperienceUnit(guidance=Lesson(text="Pin it."), conditions=Conditions(when="w"))
    assert unit.guidance_text() == "Pin it."
    old = ExperienceUnit.model_validate(
        {"guidance": {"kind": "lesson", "text": "Pin it."}, "conditions": {"when": "w"}}
    )
    assert old.guidance.decision_guide == ""
    # Legacy JSON with "reasoning" deserializes cleanly into decision_guide.
    legacy_lesson = ExperienceUnit.model_validate(
        {
            "guidance": {"kind": "lesson", "text": "Pin it.", "reasoning": "Check lockfile."},
            "conditions": {"when": "w"},
        }
    )
    assert legacy_lesson.guidance.decision_guide == "Check lockfile."
    assert "How to decide: Check lockfile." in legacy_lesson.guidance_text()
    legacy_proc = Procedure.model_validate(
        {"kind": "procedure", "name": "ship", "steps": ["a"], "reasoning": "Verify checksum."}
    )
    assert legacy_proc.decision_guide == "Verify checksum."
    procedure = Procedure(name="ship", description="d", steps=["a"], analysis="Because.")
    unit = ExperienceUnit(guidance=procedure, conditions=Conditions(when="w"))
    assert unit.guidance_text() == "ship\nd\nWhy: Because.\n1. a"


def test_units_are_titled():
    unit = _titled_lesson("Check the lock file first. Then install the package.", "an import fails")
    assert unit.title == "Check the lock file first"
    assert ExperienceUnit.model_validate({**unit.model_dump(), "title": ""}).title == unit.title
    named = unit.model_copy(update={"title": "Missing dependency"})
    assert ExperienceUnit.model_validate(named.model_dump()).title == "Missing dependency"
    assert named.content_hash() == unit.content_hash()
    assert "Missing dependency" not in named.guidance_text()
    long = _titled_lesson("word " * 60, "x").title
    assert len(long) <= 80 and long.endswith("...")
    assert _titled_lesson("先检查锁文件。然后安装依赖。", "导入失败").title == "先检查锁文件"


def _titled_lesson(text: str, when: str) -> ExperienceUnit:
    return ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when))


def test_experience_is_formed_in_chinese_unless_set_otherwise(repair_trajectory):
    cases = [("zh", "in Simplified Chinese", "尝试"), ("en", "in English", "attempt")]
    for language, asked, wording in cases:
        llm = ScriptedLLM(['{"lessons": []}'])
        ReflectiveLessonFormer(llm, language=language).form(repair_trajectory, FormationContext())
        assert asked in (llm.calls[0].system or "")
        [unit] = PrecedentFormer(language).form(repair_trajectory, FormationContext()).units
        assert wording in unit.guidance.summary


def test_corrective_lessons_keep_the_title_the_model_gives(repair_trajectory):
    llm = ScriptedLLM(['{"title": "补装缺失依赖", "text": "安装声明的依赖。", "when": "导入失败"}'])
    units = CorrectiveFormer(llm).form(repair_trajectory, FormationContext()).units
    assert "补装缺失依赖" in [u.title for u in units]


def test_procedure_former_skips_single_action_trajectory_even_with_llm():
    trivial = Trajectory(
        task="List workspace files",
        steps=[Step(action="run: ls", observation="README.md\nsrc/")],
        outcome="success",
    )
    llm = ScriptedLLM(['{"name": "list_files", "steps": ["run ls"], "when": "ls", "evidence_span": [0, 0]}'])
    result = ProcedureFormer(llm=llm).form(trivial, FormationContext())
    assert result.units == [] and llm.calls == []


def test_corrective_former_matches_narrowed_test_rerun():
    traj = Trajectory(
        task="Fix billing-client unit tests",
        steps=[
            Step(
                action="run: pytest",
                observation="ERROR collecting tests/test_client.py\n"
                "ModuleNotFoundError: No module named 'httpx'",
                error="ModuleNotFoundError: No module named 'httpx'",
            ),
            Step(action='run: pip install -e ".[dev]"', observation="Successfully installed httpx"),
            Step(action="run: pytest tests/test_client.py -q", observation="9 passed"),
        ],
        outcome="success",
    )
    result = CorrectiveFormer(language="en").form(traj, FormationContext())
    assert len(result.units) == 2 and [r.type for r in result.relations] == ["fixed_by"]
    fix = next(u for u in result.units if "corrective" in u.types)
    assert 'pip install -e ".[dev]"' in fix.guidance_text()


def test_episode_intent_clips_cleanly_without_broken_placeholder():
    from agentexp.formation.base import episode_intent

    intent = episode_intent(
        "Make the failing test suite of inventory-service pass",
        zh=True,
        error="ModuleNotFoundError: No module named '<value>'",
    )
    assert "'<v" not in intent.subject
    assert not intent.subject.endswith("<")


def test_form_shares_earlier_candidates_with_subsequent_semantic_formers(
    repair_trajectory: Trajectory,
):
    corr_reply = json.dumps(
        {
            "title": "补装缺失依赖",
            "goal": "测试缺失第三方依赖修复",
            "text": "运行 pytest 报 ModuleNotFoundError 时安装声明的依赖。",
            "analysis": "环境缺少 requirements.txt 中已声明的依赖。",
            "when": "pytest 收集阶段缺少第三方包",
        }
    )
    proc_reply = json.dumps(
        {
            "title": "恢复声明依赖流程",
            "goal": "测试缺失第三方依赖修复",
            "name": "restore_declared_deps",
            "description": "核对并安装依赖后重跑测试。",
            "steps": ["核对依赖清单", "安装声明依赖", "重跑测试"],
            "analysis": "环境缺少已声明依赖。",
            "when": "测试导入报 ModuleNotFoundError",
            "evidence_span": [0, 4],
        }
    )
    refl_reply = json.dumps({"lessons": []})
    llm = ScriptedLLM([corr_reply, proc_reply, refl_reply])
    formers = [
        CorrectiveFormer(llm),
        ProcedureFormer(llm),
        ReflectiveLessonFormer(llm),
    ]
    result = form(repair_trajectory, formers)
    # ProcedureFormer did not see the corrective lesson (so implemented_by still works),
    # while ReflectiveLessonFormer saw both the corrective lesson and procedure as proposed.
    assert "安装声明的依赖" not in llm.calls[1].prompt
    assert "安装声明的依赖" in llm.calls[2].prompt
    assert "restore declared deps" in llm.calls[2].prompt
    assert any(r.type == "implemented_by" for r in result.relations)


def test_trajectory_render_preserves_error_traceback_tail():
    head = "INFO starting test runner\n" + ("setup line\n" * 40)
    tail = "Traceback (most recent call last):\n  File 'a.py', line 9\nAssertionError: ttl 0.0 failed"
    traj = Trajectory(
        task="Fix ttl",
        steps=[Step(action="run: pytest", observation=head + tail, error="AssertionError: ttl 0.0 failed")],
        outcome="failure",
    )
    rendered = traj.render(max_chars=240)
    assert "INFO starting test runner" in rendered
    assert "AssertionError: ttl 0.0 failed" in rendered


def test_contrastive_former_rejects_single_trajectory_citation(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    reply = json.dumps(
        {
            "lessons": [
                {
                    "goal": "Resolve import errors",
                    "text": "Check requirements before editing code.",
                    "analysis": "Missing dependency.",
                    "when": "pytest fails on import",
                    "evidence": [{"trajectory": "A", "span": [0, 2]}],
                }
            ]
        }
    )
    ctx = FormationContext(history=[failed_attempt])
    res = ContrastiveLessonFormer(llm=ScriptedLLM([reply])).form(repair_trajectory, ctx)
    assert res.units == []
    assert len(res.rejected) == 1
    assert "at least 2 distinct trajectories" in res.rejected[0][1]


def test_generalizing_former_rejects_single_trajectory_citation(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    from agentexp.formation import GeneralizingLessonFormer

    reply = json.dumps(
        {
            "lessons": [
                {
                    "goal": "Resolve import errors",
                    "text": "Check requirements before editing code.",
                    "analysis": "Missing dependency.",
                    "when": "pytest fails on import",
                    "evidence": [{"trajectory": "T1", "span": [0, 2]}],
                }
            ]
        }
    )
    former = GeneralizingLessonFormer(llm=ScriptedLLM([reply]), min_group=2)
    res = former.form(repair_trajectory, FormationContext(history=[failed_attempt]))
    assert res.units == []
    assert len(res.rejected) == 1
    assert "at least 2 distinct trajectories" in res.rejected[0][1]


def test_m2_grounding_rules_stay_isolated_from_document_former(repair_trajectory: Trajectory):
    from agentexp.formation import DocumentFormer
    from agentexp.formation.base import TRAJECTORY_GROUNDING_HELP
    from agentexp.io.documents import read_text, to_trajectory

    assert '"excludes": true' in TRAJECTORY_GROUNDING_HELP
    llm = ScriptedLLM(['{"lessons": []}'])
    ReflectiveLessonFormer(llm).form(repair_trajectory, FormationContext())
    assert TRAJECTORY_GROUNDING_HELP in (llm.calls[0].system or "")
    reader = ScriptedLLM(lambda prompt: '{"lessons": [], "procedures": []}')
    document = to_trajectory(read_text("# Guide\n\nInstall declared dependencies first."))
    DocumentFormer(reader).form(document, FormationContext())
    assert reader.calls
    for call in reader.calls:
        assert "Strict cited-span grounding" not in f"{call.system or ''}{call.prompt}"


def _run(action: str, observation: str = "ok", error: str | None = None) -> Step:
    return Step(action=f"run: {action}", observation=observation, error=error)


def _fixes(*steps: Step) -> list[ExperienceUnit]:
    trajectory = Trajectory(task="Fix the tests", steps=list(steps), outcome="success")
    units = CorrectiveFormer(language="en").form(trajectory, FormationContext()).units
    return [u for u in units if u.types == ["corrective"]]


HTTPX = "ModuleNotFoundError: No module named 'httpx'"
INSTALL = "pip install -e ."


def test_a_narrowed_diagnosis_does_not_hide_the_repair_a_full_rerun_confirms():
    [fix] = _fixes(
        _run("pytest", f"ERROR collecting tests/test_client.py\n{HTTPX}", HTTPX),
        _run("pytest tests/test_client.py", HTTPX, HTTPX),
        _run(INSTALL),
        _run("pytest", "9 passed"),
    )
    assert fix.evidence[0].step_span == (0, 3)
    assert INSTALL in fix.guidance_text()


def test_a_later_narrowed_rerun_confirms_when_an_earlier_one_still_failed():
    [fix] = _fixes(
        _run("pytest", f"ERROR collecting tests/test_client.py\n{HTTPX}", HTTPX),
        _run("pytest tests/test_client.py -x", HTTPX, HTTPX),
        _run(INSTALL),
        _run("pytest ./tests/test_client.py -q 2>&1 | tail -5", "9 passed"),
    )
    assert fix.evidence[0].step_span[1] == 3


@pytest.mark.parametrize(
    ("output", "rerun"),
    [
        ("FAILED tests/test_billing.py::test_total - E", "pytest tests/test_utils.py"),
        ("FAILED tests/test_billing.py::test_total - E", "pytest --collect-only tests/"),
        ("FAILED tests/test_billing.py::test_total - E", "pytest tests/test_billing.py -k tax"),
        ("FAILED tests/test_billing.py::test_total - E", "pytest tests/test_billing.py::test_tax"),
        # One of two failing files passes: the other may still fail.
        ("FAILED tests/test_a.py::test_x - E\nFAILED tests/test_b.py::test_y - E",
         "pytest tests/test_a.py"),
        ("AssertionError: total", "pytest tests/test_utils.py"),
    ],
)
def test_a_narrowed_rerun_that_skips_the_failure_confirms_nothing(output: str, rerun: str):
    assert not _fixes(
        _run("pytest", output, "AssertionError: total"),
        Step(action="edit: billing.py", observation="ok"),
        _run(rerun, "3 passed"),
    )


@pytest.mark.parametrize("target", ["tests/", "tests/test_a.py", "tests/test_a.py::test_x"])
def test_a_narrowed_rerun_that_covers_the_failure_confirms_it(target: str):
    steps = [
        _run("pytest", "FAILED tests/test_a.py::test_x - E", "AssertionError: total"),
        Step(action="edit: a.py", observation="ok"),
        _run(f"pytest {target}", "1 passed"),
    ]
    assert len(_fixes(*steps)) == 1
    steps[1] = _run("cat a.py")  # passing alone after only reading shows no repair
    assert not _fixes(*steps)


def test_narrowed_unittest_reruns_are_recognized():
    output = f"ERROR: tests.test_client (unittest.loader._FailedTest.tests.test_client)\n{HTTPX}"
    failed = _run("python -m unittest", output, HTTPX)
    assert _fixes(failed, _run(INSTALL), _run("python -m unittest tests.test_client", "OK"))
    assert not _fixes(failed, _run(INSTALL), _run("python -m unittest tests.test_utils", "OK"))


def test_generalizing_former_may_restate_an_unadmitted_candidate(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    from agentexp.formation import GeneralizingLessonFormer

    lesson = {
        "goal": "Resolve import errors",
        "text": "Check declared dependencies first.",
        "analysis": "A declared package is missing.",
        "when": "pytest fails on import",
    }
    llm = ScriptedLLM(
        [
            json.dumps({"lessons": [{**lesson, "evidence_spans": [[0, 1]]}]}),
            json.dumps({"lessons": []}),
            json.dumps(
                {
                    "lessons": [
                        {
                            **lesson,
                            "evidence": [
                                {"trajectory": "T1", "span": [0, 1]},
                                {"trajectory": "T2", "span": [0, 1]},
                            ],
                        }
                    ]
                }
            ),
        ]
    )
    retained = _titled_lesson("Pin versions.", "a build drifts")
    formers = [
        ReflectiveLessonFormer(llm),
        ReflectiveLessonFormer(llm),
        GeneralizingLessonFormer(llm, min_group=2),
    ]
    context = FormationContext(history=[failed_attempt], existing=[retained])
    result = form(repair_trajectory, formers, context)
    assert [len({e.trajectory_id for e in u.evidence}) for u in result.units] == [1, 2]
    _, reflective, generalizing = (c.prompt for c in llm.calls)
    for prompt in (reflective, generalizing):
        kept, proposed = prompt.split("Candidates proposed earlier in this run")
        assert "Pin versions." in kept and "Check declared dependencies" not in kept
        assert "Check declared dependencies" in proposed
    assert "Do not restate or paraphrase these candidates" in reflective
    assert "Propose one of them again only if" in generalizing


def test_blank_lessons_are_rejected(repair_trajectory: Trajectory):
    blank = {"goal": "g", "text": " ", "analysis": "a", "when": "w", "evidence_spans": [[0, 1]]}
    llm = ScriptedLLM([json.dumps({"lessons": [blank]})])
    result = form(repair_trajectory, [ReflectiveLessonFormer(llm)])
    assert result.units == []
    assert "missing directive text" in result.rejected[0][1]


def test_a_replay_with_the_source_id_does_not_replace_the_source(repair_trajectory: Trajectory):
    replay = repair_trajectory.model_copy(update={"steps": repair_trajectory.steps[:1]})
    result = form(repair_trajectory, [ProcedureFormer(verifier=lambda unit: replay)])
    assert len(result.units) == 1 and not result.rejected


def test_existing_help_reserves_budget_for_retained_experience():
    from agentexp.formation.base import existing_help

    existing = [_titled_lesson(f"Retained rule {i}.", f"case {i}") for i in range(12)]
    proposed = [_titled_lesson(f"Proposed rule {i}.", f"run {i}") for i in range(18)]
    rendered = existing_help(FormationContext(existing=existing, proposed=proposed))
    assert "[R1]" in rendered and "[R8]" in rendered and "[R9]" not in rendered
    assert "[P1]" in rendered and "[P8]" in rendered and "[P9]" not in rendered


def test_render_numbered_trajectory_reports_sliced_span_bounds(repair_trajectory: Trajectory):
    from agentexp.formation.base import render_numbered_trajectory

    rendered = render_numbered_trajectory(repair_trajectory, (1, 3))
    assert rendered.splitlines()[0] == "Valid step indices: 1..3 (0-based, inclusive)"


def test_contrastive_former_uses_id_attribute_and_accepts_attempt_prefixed_labels(
    repair_trajectory: Trajectory, failed_attempt: Trajectory
):
    reply = json.dumps(
        {
            "lessons": [
                {
                    "goal": "Resolve import errors",
                    "text": "Check requirements before editing code.",
                    "analysis": "Missing dependency.",
                    "when": "pytest fails on import",
                    "evidence": [
                        {"trajectory": "attempt_A", "span": [0, 2]},
                        {"trajectory": "attempt B", "span": [0, 1]},
                    ],
                }
            ]
        }
    )
    llm = ScriptedLLM([reply])
    res = ContrastiveLessonFormer(llm=llm).form(
        repair_trajectory, FormationContext(history=[failed_attempt])
    )
    assert '<attempt id="A"' in llm.calls[0].prompt and '<attempt id="B"' in llm.calls[0].prompt
    assert len(res.units) == 1
    assert {e.trajectory_id for e in res.units[0].evidence} == {
        repair_trajectory.id,
        failed_attempt.id,
    }


@pytest.mark.parametrize(
    ("output", "rerun"),
    [
        # Directory target tests/client/ must not match sibling file tests/client.py.
        ("FAILED tests/client.py::test_x - E", "pytest tests/client/"),
        # Attached short flags, ignore-glob, and || true exit masking.
        ("FAILED tests/test_a.py::test_x - E", "pytest tests/test_a.py -kother"),
        ("FAILED tests/test_a.py::test_x - E", "pytest tests/test_a.py -mfast"),
        ("FAILED tests/test_a.py::test_x - E", "pytest tests/ --ignore-glob=tests/test_a.py"),
        ("FAILED tests/test_a.py::test_x - E", "pytest tests/test_a.py || true"),
        # Passing file printed in progress output must not confirm the failing file.
        ("tests/test_a.py ....\ntests/test_b.py F", "pytest tests/test_a.py"),
    ],
)
def test_narrowed_rerun_rejects_sibling_prefix_masked_or_passing_file(output: str, rerun: str):
    assert not _fixes(
        _run("pytest", output, "AssertionError: total"),
        Step(action="edit: billing.py", observation="ok"),
        _run(rerun, "3 passed"),
    )


@pytest.mark.parametrize(
    "rerun",
    [
        "pytest tests/test_client.py; echo ok",
        "pytest tests/test_client.py|tail -5",
        "pytest tests/test_client.py 2>/dev/null",
        "pytest --maxfail 1 tests/test_client.py",
    ],
)
def test_narrowed_rerun_handles_shell_tails_and_value_flags(rerun: str):
    [fix] = _fixes(
        _run("pytest", f"ERROR collecting tests/test_client.py\n{HTTPX}", HTTPX),
        _run(INSTALL),
        _run(rerun, "9 passed"),
    )
    assert fix.evidence[0].step_span == (0, 2)


def test_narrowed_rerun_rejects_runner_specific_filters():
    assert not _fixes(
        _run("go test", "FAIL pkg/client", "test failed"),
        Step(action="edit: client.go", observation="ok"),
        _run("go test -run TestOther pkg/client", "ok"),
    )
    assert not _fixes(
        _run("cargo test", "test client::basic ... FAILED", "test failed"),
        Step(action="edit: src/client.rs", observation="ok"),
        _run("cargo test --skip basic client", "test result: ok"),
    )
