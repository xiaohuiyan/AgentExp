"""Local admission and marginal evidence checks for intent-first retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agentexp.text import situation_terms

if TYPE_CHECKING:
    from agentexp.model import ExperienceUnit
    from agentexp.utilization.context import Query
    from agentexp.utilization.retrieval import Candidate


# Common task words do not establish that two problems share a subject.
# fmt: off
_GENERIC = {
    "如何", "什么", "需要", "方法", "进行", "选择", "使用",
    "设计", "确定", "评估", "方案", "策略", "是否", "模型",
    "任务", "数据", "效果", "系统", "问题", "训练", "结果",
    "技术", "不同", "通过", "提高", "实现", "分析", "指标",
    "研究", "测试", "model", "models", "task", "data", "choose",
    "use", "using", "design", "evaluate", "method", "system",
}
# fmt: on
_OFFLINE = re.compile(
    r"禁止联网|不能联网|不允许联网|不得联网|无网络|不联网|全程离线|"
    r"\b(?:offline[- ]only|without (?:internet|network)|no internet)\b",
    re.I,
)
_NEEDS_NETWORK = re.compile(
    r"(?<!不)(?<!无)(?:必须联网|需要联网|要求联网|依赖在线服务|必须访问外网)|"
    r"(?<!not )\brequires? (?:an? )?(?:internet|network) (?:connection|access)\b",
    re.I,
)


def _terms(text: str) -> set[str]:
    return situation_terms(text) - _GENERIC


def explicit_conflict(unit: ExperienceUnit, task: str) -> str | None:
    """Only act on explicit incompatibilities. Unknown prerequisites stay open."""
    facets = unit.conditions.facets()
    for cond in facets.exclusions:
        if cond.key:
            continue  # the keyed checker owns structured conditions
        clause = cond.statement.strip().casefold()
        if clause and clause in {s.strip().casefold() for s in re.split(r"[，。；,;\n]", task)}:
            return "explicit exclusion"
    if _OFFLINE.search(task):
        required = [unit.conditions.when] + [
            c.statement for c in unit.conditions.items if c.essential and not c.excludes
        ]
        if any(_NEEDS_NETWORK.search(s) for s in required):
            return "online prerequisite conflicts with offline task"
    return None


@dataclass(frozen=True)
class Fit:
    strength: float
    anchors: frozenset[str]
    point: int | None
    source: str | None

    def marginal(self, others: list[Fit]) -> float:
        """Additional support must justify taking space from the rest of the task."""
        if not others:
            return self.strength
        fresh = self.point is not None and all(x.point != self.point for x in others)
        repeated = any(self.source and self.source == x.source for x in others)
        novelty = self.anchors.difference(*(x.anchors for x in others))
        cost = 0.020 * len(others)
        if not fresh:
            cost += 0.028 + (0.04 if not novelty else 0)
        if repeated:
            cost += 0.035
        return self.strength - cost


class Applicability:
    """Assess the member's positive scope independently of its rank or node label."""

    def __init__(self, query: Query):
        self.task = "\n".join([query.task, query.focus_text()]).strip()
        self.raw = _terms(self.task)
        self.points = [_terms(p) for p in query.points]

    def assess(self, c: Candidate) -> Fit | str:
        unit = c.unit
        conflict = explicit_conflict(unit, self.task)
        if conflict:
            return conflict
        scope = _terms(" ".join(unit.conditions.facets().task))
        intent = _terms(unit.intent.text() if unit.intent else unit.title)
        point = c.demand
        focus = self.points[point] if point is not None and 0 <= point < len(self.points) else set()
        matched = (intent | scope) & self.raw
        focused = (intent | scope) & focus
        if not focused:
            point = None
        anchors = matched | focused
        # A decision paraphrase can broaden recall. It must not by itself make an
        # unrelated document applicable. Lexical-only libraries use explicit overlap.
        if c.semantic is None:
            if not anchors and not (self.raw & _terms(unit.guidance_text())):
                return "no matching task or intent"
            coverage = len(anchors) / max(1, min(len(self.raw | focus), len(scope | intent)))
            subject = _terms(unit.intent.subject) if unit.intent else set()
            exact = bool(subject and subject <= self.raw)
            strength = max(coverage, c.relevance if anchors else 0.0, 0.85 if exact else 0.0)
        else:
            strength = c.semantic
            if self.points and self.raw:
                # Outside the original query's shortlist, give a focused match
                # partial credit only. Do not infer a zero cosine from absence.
                direct = c.task_similarity if c.task_similarity is not None else 0.55
                strength -= 0.25 * max(0, c.semantic - direct)
            if not matched:
                strength -= 0.055
            else:
                strength += min(0.025, 0.005 * len(matched))
                if intent & self.raw and scope & self.raw:
                    strength += 0.01
            if unit.intent and _terms(unit.intent.decision_variable) & (self.raw | focus):
                strength += 0.01
        return Fit(strength, frozenset(anchors), point, unit.source)
