from helpers import EMBEDDER, admit, env_check_lesson

from agentexp.evaluation import diagnose
from agentexp.evaluation.diagnostics import goal_leak_reason, shared_run
from agentexp.model import Conditions, EvidenceRef, ExperienceUnit, Lesson, Precedent

QUERIES = ["Fix the import errors of the billing service tests: ModuleNotFoundError"]


def lesson(text: str, when: str, **kw) -> ExperienceUnit:
    return ExperienceUnit(guidance=Lesson(text=text), conditions=Conditions(when=when), **kw)


def kinds(findings, unit_id):
    return {f.kind for f in findings if f.unit_id == unit_id}


def test_shared_run_weighs_words_and_cjk_characters():
    assert shared_run("restore the shop api project", "the shop-api project")[1] == 6
    run, weight = shared_run("核对保险公司偿付能力充足率", "请对比国内保险公司偿付能力的变化")
    assert (run, weight) == ("保险公司偿付能力", 8)


def test_an_abstract_lesson_passes(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(store, env_check_lesson(repair_trajectory.id))
    assert kinds(diagnose(store, EMBEDDER, queries=QUERIES), unit.id) == set()


def test_a_lesson_that_names_its_source_case_is_bound(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(
        store,
        lesson(
            "When the failing test suite of the shop-api project breaks, reinstall requests.",
            "ModuleNotFoundError at import",
            evidence=[EvidenceRef(trajectory_id=repair_trajectory.id, step_span=(0, 3))],
        ),
    )
    [finding] = diagnose(store, EMBEDDER)
    assert (finding.unit_id, finding.kind) == (unit.id, "bound")
    assert "from its source task" in finding.detail


def test_a_lesson_that_copies_a_held_out_query_is_bound(store):
    unit = admit(store, lesson("先核对保险公司偿付能力充足率的口径。", "保险行业研究"))
    findings = diagnose(store, EMBEDDER, queries=["请比较国内主要保险公司偿付能力充足率"])
    assert "bound" in kinds(findings, unit.id)


def test_precedents_may_name_their_case(store, repair_trajectory):
    store.put_trajectory(repair_trajectory)
    unit = admit(
        store,
        ExperienceUnit(
            guidance=Precedent(
                trajectory_id=repair_trajectory.id,
                summary="Made the failing test suite of the shop-api project pass.",
            ),
            conditions=Conditions(when="tests fail at import time"),
        ),
    )
    assert "bound" not in kinds(diagnose(store, EMBEDDER), unit.id)


def test_long_and_unreachable_units_are_reported(store):
    long = admit(store, lesson("Check the import path. " * 60, "ModuleNotFoundError at import"))
    unrelated = admit(store, lesson("Pin the flask version.", "deploying a flask app"))
    findings = diagnose(store, EMBEDDER, queries=QUERIES)
    assert kinds(findings, long.id) == {"long"}
    assert kinds(findings, unrelated.id) == {"unreachable"}
    # Without queries nothing can be called unreachable.
    assert "unreachable" not in {f.kind for f in diagnose(store, EMBEDDER)}


def test_goal_leak_flags_prescriptive_goals_and_allows_objectives(store):
    leaked_prefix = admit(
        store,
        lesson(
            "Use float32 for RoPE.",
            "long-context inference",
            goal="强制 RoPE 计算使用 float32 避免长上下文精度丢失",
        ),
    )
    leaked_option = admit(
        store,
        lesson(
            "Prefer GReaTer for math prompt optimization.",
            "optimizing math prompts",
            goal="数学推理任务优先选 GReaTer 优化提示",
        ),
    )
    leaked_param = admit(
        store,
        lesson(
            "Set beta to 30%.",
            "cross-lingual fine-tuning",
            goal="将移位投影层比例β设为30%",
        ),
    )
    clean = admit(
        store,
        lesson(
            "Pick an uncertainty estimator suited to open vs. multiple-choice QA.",
            "choosing QA uncertainty estimator",
            goal="按问答任务类型选择合适的不确定性估计方法",
        ),
    )
    findings = diagnose(store, EMBEDDER)
    assert "goal_leak" in kinds(findings, leaked_prefix.id)
    assert "goal_leak" in kinds(findings, leaked_option.id)
    assert "goal_leak" in kinds(findings, leaked_param.id)
    assert "goal_leak" not in kinds(findings, clean.id)
    assert goal_leak_reason("Use Ring Attention for long sequence training") is not None
    assert goal_leak_reason("Select parallelization strategy for long sequences") is None
