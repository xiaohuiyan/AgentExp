"""Goal backfill parses the refs models echo back and reports the units it could not fill."""

import json

from agentexp import ExperienceLibrary
from agentexp.llm.base import ScriptedLLM
from agentexp.model import Conditions, ExperienceUnit, Lesson


def _unit() -> ExperienceUnit:
    return ExperienceUnit(
        title="按条件而非来源任务建索引",
        guidance=Lesson(text="使用适用条件和错误症状作为检索键。"),
        conditions=Conditions(when="设计经验库索引结构时"),
        status="candidate",
        origin="imported",
    )


def test_bracketed_refs_are_accepted(store):
    # Models echo the prompt's "[U1]" label; that must not drop the whole batch.
    unit = _unit()
    store.put_unit(unit)
    reply = json.dumps({"items": [{"ref": "[U1]", "goal": "经验检索索引设计"}]})
    lib = ExperienceLibrary(store, llm=ScriptedLLM([reply]))
    summary = lib.backfill_goals()
    assert (summary["updated_units"], summary["failed_units"]) == (1, 0)
    assert lib.get(unit.id).goal == "经验检索索引设计"


def test_failed_batch_is_reported(store):
    unit = _unit()
    store.put_unit(unit)
    lib = ExperienceLibrary(store, llm=ScriptedLLM(["not json"]))
    summary = lib.backfill_goals()
    assert (summary["updated_units"], summary["failed_units"], summary["pending_units"]) == (
        0,
        1,
        1,
    )
