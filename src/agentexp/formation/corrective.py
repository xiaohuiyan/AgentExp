"""Corrective experience: link an observed error to the change that resolved it."""

from __future__ import annotations

from dataclasses import dataclass

from agentexp.formation.base import (
    ANALYSIS_HELP,
    CONDITION_KEY_HELP,
    DEFAULT_LANGUAGE,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    language_help,
    modifies_environment,
    normalize_error,
    write_permission,
)
from agentexp.llm.base import LLM, complete_json
from agentexp.model import (
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Precedent,
    Relation,
    Reliability,
    Trajectory,
)


class _CorrectionOut(ReasonedOut):
    text: str
    when: str
    conditions: list[ConditionOut] = []


@dataclass
class _Repair:
    error_step: int
    fix_step: int
    confirm_step: int
    error: str


class CorrectiveFormer:
    """Finds an action that failed, a later rerun of the same action that succeeded, and the
    step just before the rerun as the change that resolved the error. Proposes a failure
    precedent and a corrective lesson joined by an observed ``fixed_by`` relation.

    With an LLM, the lesson text and conditions are generalized from the same grounded spans.
    """

    name = "corrective"

    def __init__(self, llm: LLM | None = None, *, language: str = DEFAULT_LANGUAGE) -> None:
        self.llm = llm
        self.language = language

    def form(self, trajectory: Trajectory, context: FormationContext) -> FormationResult:
        result = FormationResult()
        seen: set[str] = set()
        for repair in _find_repairs(trajectory):
            signature = normalize_error(repair.error)
            if signature in seen:
                continue
            seen.add(signature)
            failure, fix = self._units(trajectory, repair, signature)
            result.units += [failure, fix]
            result.relations.append(
                Relation(
                    type="fixed_by",
                    src=failure.id,
                    dst=fix.id,
                    check="observed",
                    evidence=[
                        EvidenceRef(
                            trajectory_id=trajectory.id,
                            step_span=(repair.error_step, repair.confirm_step),
                        )
                    ],
                )
            )
        return result

    def _units(
        self, trajectory: Trajectory, repair: _Repair, signature: str
    ) -> tuple[ExperienceUnit, ExperienceUnit]:
        steps = trajectory.steps
        failed = steps[repair.error_step].action
        fixing = steps[repair.fix_step].action
        diagnosis = [s.action for s in steps[repair.error_step + 1 : repair.fix_step]]
        reliability = Reliability(label_source=trajectory.label_source())
        zh = self.language == "zh"
        failure = ExperienceUnit(
            guidance=Precedent(
                trajectory_id=trajectory.id,
                step_span=(repair.error_step, repair.error_step),
                summary=(
                    f"运行 `{failed}` 失败：{repair.error}"
                    if zh
                    else f"Running `{failed}` failed with: {repair.error}"
                ),
            ),
            conditions=Conditions(
                when=f"`{failed}` 以类似错误失败之后：{signature}"
                if zh
                else f"after `{failed}` fails with an error like: {signature}"
            ),
            evidence=[
                EvidenceRef(
                    trajectory_id=trajectory.id,
                    step_span=(repair.error_step, repair.error_step),
                )
            ],
            reliability=reliability,
            types=["failure"],
            granularity="step",
            application="interpretation",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )
        if zh:
            text = f"当 `{failed}` 以类似 `{signature}` 的错误失败时，解决它的改动是 `{fixing}`"
            if diagnosis:
                text += f"，此前的诊断步骤：{'; '.join(diagnosis)}"
            text += f"。重新运行 `{failed}` 进行确认。"
            when = f"出现类似错误：{signature}"
        else:
            text = (
                f"When `{failed}` fails with an error like `{signature}`, "
                f"the change that resolved it was `{fixing}`"
            )
            if diagnosis:
                text += f", after diagnosing with: {'; '.join(diagnosis)}"
            text += f". Confirm by rerunning `{failed}`."
            when = f"an error like: {signature}"
        # The lesson still informs a diagnosis where the fix cannot be made, so the
        # permission it assumes is stated but not essential.
        conditions: list = (
            [write_permission(False, self.language)] if modifies_environment(fixing) else []
        )
        derived = False
        analysis = ""
        title = ""
        confirm = steps[repair.confirm_step].action
        if self.llm is not None:
            prompt = (
                "An agent hit an error and later resolved it. Generalize the repair into one "
                "lesson for comparable situations, scoped as narrowly as this single case "
                "supports.\n\n"
                f"{trajectory.render((repair.error_step, repair.confirm_step))}\n\n"
                f"Error (step {repair.error_step}): {repair.error}\n"
                f"Change that resolved it (step {repair.fix_step}): {fixing}\n"
                f"Confirmation (step {repair.confirm_step}): {confirm}\n\n"
                f"{ANALYSIS_HELP} Here the analysis explains why the error occurred and why "
                "the change resolved it.\n\n"
                f"{CONDITION_KEY_HELP}\n\n{language_help(self.language)}"
            )
            out = complete_json(self.llm, prompt, _CorrectionOut)
            if out is not None:
                title, text, when = out.title, out.text, out.when
                analysis = out.analysis  # one run: decision reasoning is not asked for
                conditions = [c.to_condition() for c in out.conditions]
                derived = True
        fix = ExperienceUnit(
            title=title,
            guidance=Lesson(text=text, analysis=analysis),
            conditions=Conditions(when=when, items=conditions),
            evidence=[
                EvidenceRef(
                    trajectory_id=trajectory.id,
                    step_span=(repair.error_step, repair.confirm_step),
                    derived=derived,
                )
            ],
            reliability=reliability,
            types=["corrective"],
            granularity="subtask",
            application="decision",
            formed_by=self.name,
            task_family=trajectory.task_family,
        )
        return failure, fix


def _find_repairs(trajectory: Trajectory) -> list[_Repair]:
    steps = trajectory.steps
    repairs = []
    for i, error in trajectory.errors():
        rerun = next(
            (j for j in range(i + 1, len(steps)) if steps[j].action == steps[i].action),
            None,
        )
        # A rerun that still fails is not a confirmed fix; an immediate rerun has no fix step.
        if rerun is None or steps[rerun].error or rerun == i + 1:
            continue
        repairs.append(_Repair(error_step=i, fix_step=rerun - 1, confirm_step=rerun, error=error))
    return repairs
