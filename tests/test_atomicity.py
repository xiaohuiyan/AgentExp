"""Tests for standalone readability & atomicity evaluation."""

from __future__ import annotations

import json

from agentexp.evaluation import (
    AtomicityEvaluator,
    detect_dangling_markers,
    evaluate_atomicity_units,
    summarize_atomicity,
)
from agentexp.model import Condition, Conditions, ExperienceUnit, Lesson


class _FakeLLM:
    name = "fake:atomicity"

    def __init__(self, payloads: list[dict]) -> None:
        self._payloads = list(payloads)
        self.prompts: list[str] = []

    def complete(self, prompt: str, *, system: str | None = None) -> str:
        self.prompts.append(prompt)
        return json.dumps(self._payloads.pop(0), ensure_ascii=False)


def _unit(text: str, when: str, *, title: str = "t") -> ExperienceUnit:
    return ExperienceUnit(
        title=title,
        guidance=Lesson(text=text),
        conditions=Conditions(
            when=when,
            items=[Condition(kind="task", statement="scope info", essential=False)],
        ),
        source="doc:secret-paper-title",
    )


def test_detect_dangling_markers() -> None:
    bad = _unit("变体数量 k 在 2–10 时，该方法的 F1 平稳，表中优于基线。", "设定变体数量时")
    hits = detect_dangling_markers(bad)
    assert "method_pronoun" in hits
    assert "table_figure_ref" in hits
    assert "bare_baseline_ref" in hits

    good = _unit(
        "在基于被测程序引导生成多个程序变体的差分测试中，当程序变体数量增加到 6 以上时收益递减。",
        "为多程序变体差分测试设定生成预算时",
    )
    assert detect_dangling_markers(good) == {}


def test_atomicity_evaluator_is_blind_to_source_title_and_summarizes() -> None:
    u1 = _unit("该方法的精度平稳，表中优于基线。", "设定 k 时", title="变体数 k")
    u2 = _unit(
        "评估竞争编程推理能力时，应额外在训练截止日期后的新题上评测，避免把题解记忆当成推理。",
        "比较模型竞争编程泛化能力时",
        title="截止日期后题目评测",
    )
    llm = _FakeLLM(
        [
            {
                "score": 2,
                "standalone_actionable": False,
                "dangling_references": ["该方法", "表中", "k"],
                "missing_context": ["未说明任务场景与方法机制"],
                "comment": "存在多处悬空指代，脱离原文无法独立理解。",
            },
            {
                "score": 5,
                "standalone_actionable": True,
                "dangling_references": [],
                "missing_context": [],
                "comment": "任务与做法完全自包含，可直接独立使用。",
            },
        ]
    )
    run = evaluate_atomicity_units([u1, u2], llm, max_concurrency=1)
    assert not run.errors
    assert len(run.results) == 2
    assert all("secret-paper-title" not in p for p in llm.prompts)

    summary = summarize_atomicity([u1, u2], run.results)
    assert summary["mean"] == 3.5
    assert summary["standalone_actionable_rate"] == 0.5
    assert summary["has_dangling_ref_rate"] == 0.5
    assert summary["regex_dangling_rate"] == 0.5
    assert AtomicityEvaluator(llm).name == "atomicity"


def test_normalize_domain_and_render_with_domain_task() -> None:
    from agentexp.formation.document import normalize_domain
    from agentexp.organization.keys import index_key_texts
    from agentexp.store.sqlite import SQLiteGraphStore
    from agentexp.utilization.adaptation import DirectUse
    from agentexp.utilization.context import Context, Query
    from agentexp.utilization.selection import Selected, Selection

    assert normalize_domain("SE / Test Generation") == "SE / Test Generation"
    assert normalize_domain("software engineering: Differential Testing") == "SE / Differential Testing"
    assert normalize_domain("nlp/Evaluation") == "NLP / Evaluation"
    assert normalize_domain("UnknownDomain / Foo") is None
    assert normalize_domain("") is None

    unit = ExperienceUnit(
        title="变体数量预算选择",
        domain="SE / Test Generation",
        goal="程序变体差分测试用例生成",
        guidance=Lesson(text="先从少量程序变体开始验证流程。"),
        conditions=Conditions(when="规划程序变体生成预算时"),
        tags=["document"],
    )
    assert unit.goal == "程序变体差分测试用例生成"
    store = SQLiteGraphStore(":memory:")
    keys = index_key_texts(store, unit)
    assert ("goal", "程序变体差分测试用例生成") in keys
    assert any(k == "tag" and "SE / Test Generation" in v for k, v in keys)

    sel = Selection(
        decision="use",
        items=[Selected(unit=unit, score=1.0, source="match", checks=[], open_checks=[], utility=0.5)],
    )
    rendered = DirectUse().adapt(sel, Query(task="q"), Context()).render()
    assert "[SE / Test Generation · 程序变体差分测试用例生成]" in rendered
