"""Corrective experience: link an observed error to the change that resolved it."""

from __future__ import annotations

import json
import re
import shlex
from dataclasses import dataclass

from agentexp.formation.base import (
    CONDITION_KEY_HELP,
    DECISION_GUIDE_HELP,
    DEFAULT_LANGUAGE,
    TRAJECTORY_GROUNDING_HELP,
    ConditionOut,
    FormationContext,
    FormationResult,
    ReasonedOut,
    clip,
    episode_intent,
    existing_help,
    language_help,
    modifies_environment,
    normalize_error,
    render_numbered_trajectory,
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
    Step,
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
    last change before the rerun as what resolved the error. A test run that is never repeated
    in full may be confirmed by rerunning the part that failed. Proposes a failure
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
            failure, fix = self._units(trajectory, repair, signature, context)
            if fix is None:
                continue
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
        self,
        trajectory: Trajectory,
        repair: _Repair,
        signature: str,
        context: FormationContext | None = None,
    ) -> tuple[ExperienceUnit, ExperienceUnit | None]:
        context = context or FormationContext()
        steps = trajectory.steps
        failed = steps[repair.error_step].action
        fixing = steps[repair.fix_step].action
        diagnosis = [
            s.action
            for idx, s in enumerate(
                steps[repair.error_step + 1 : repair.confirm_step], repair.error_step + 1
            )
            if idx != repair.fix_step
        ]
        reliability = Reliability(label_source=trajectory.label_source())
        zh = self.language == "zh"
        short_failed = clip(failed, 80)
        failure = ExperienceUnit(
            intent=episode_intent(trajectory.task, zh, signature),
            goal=(
                f"运行 `{short_failed}` 并排查执行失败"
                if zh
                else f"Run `{short_failed}` and diagnose execution failure"
            ),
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
        decision_guide = ""
        title = ""
        goal = (
            f"修复 `{short_failed}` 的执行错误"
            if zh
            else f"Resolve execution failure of `{short_failed}`"
        )
        confirm = steps[repair.confirm_step].action
        if self.llm is not None:
            system = (
                "An agent hit an error and later resolved it. Generalize the repair into one "
                "reusable lesson for comparable situations, scoped as narrowly as this single "
                "case supports. Include the concrete observable verification signal from the "
                "confirmation step. Add an \"excludes\": true condition only when the cited steps "
                "show a situation in which the repair should not be followed; that the same "
                "error could have another cause is not such evidence. Describe the underlying "
                "error symptom and root cause in general terms. If existing experience already "
                'covers this repair, return {"text": "", "when": ""}.\n\n'
                f"{TRAJECTORY_GROUNDING_HELP}\n\n"
                f"{DECISION_GUIDE_HELP} Here the analysis (REQUIRED, non-empty) explains why "
                "the error occurred and why the change resolved it.\n\n"
                f"{CONDITION_KEY_HELP}"
            )
            lang = language_help(self.language)
            if lang:
                system = f"{system}\n\n{lang}"
            prompt = (
                existing_help(context)
                + "<repair_segment>\n"
                + render_numbered_trajectory(trajectory, (repair.error_step, repair.confirm_step))
                + "\n</repair_segment>\n\n"
                f"Error (step {repair.error_step}): {repair.error}\n"
                f"Change that resolved it (step {repair.fix_step}): {fixing}\n"
                f"Confirmation (step {repair.confirm_step}): {confirm}"
            )
            out = complete_json(self.llm, prompt, _CorrectionOut, system=system)
            # Malformed output yields nothing rather than the rule-based lesson: an LLM-backed
            # former does not fall back to a heuristic guess (design.md section 4), and the
            # failure precedent goes with its lesson, as when existing experience covers it.
            if out is None or not out.text.strip():
                return failure, None
            title, goal, text, when = out.title, out.goal.strip(), out.text, out.when
            analysis = out.analysis
            decision_guide = out.decision_guide
            conditions = [c.to_condition() for c in out.conditions]
            derived = True
        fix = ExperienceUnit(
            title=title,
            goal=goal,
            intent=out.intent if derived else episode_intent(trajectory.task, zh, signature),
            guidance=Lesson(text=text, analysis=analysis, decision_guide=decision_guide),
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


_TOOL_CALL = re.compile(r"^\s*([A-Za-z_]\w*)\((.*)\)\s*$", re.DOTALL)
_RUN_PREFIX = re.compile(r"^\s*run\s*:\s*", re.IGNORECASE)


def _extract_command(action: str) -> tuple[str, str] | None:
    """Return ``(tool, raw_command)`` from a shell/tool action, or ``None`` if not a command."""
    raw = action.strip()
    if not raw:
        return None
    tool = ""
    match = _TOOL_CALL.match(raw)
    if match:
        tool, payload = match.group(1), match.group(2).strip()
        try:
            args = json.loads(payload)
        except ValueError:
            return None
        if not isinstance(args, dict):
            return None
        cmd = args.get("cmd") or args.get("command")
        if not isinstance(cmd, str) or not cmd.strip():
            return None
        raw = cmd.strip()
    else:
        raw = _RUN_PREFIX.sub("", raw)
    return tool, raw


def _command_signature(action: str) -> tuple[str, ...] | None:
    """Normalized command tokens (without CLI option flags) for shell/test actions so a rerun
    like ``pytest -q`` matches an earlier failed ``pytest``."""
    extracted = _extract_command(action)
    if extracted is None:
        return None
    tool, raw = extracted
    try:
        tokens = shlex.split(raw)
    except ValueError:
        tokens = raw.split()
    core = [t for t in tokens if not t.startswith("-")]
    if not core:
        return None
    return (tool, *core) if tool else tuple(core)


_TEST_RUNNERS: tuple[tuple[str, ...], ...] = (
    ("pytest",),
    ("py.test",),
    ("python", "pytest"),
    ("python3", "pytest"),
    ("uv", "run", "pytest"),
    ("cargo", "test"),
    ("go", "test"),
    ("npm", "test"),
    ("pnpm", "test"),
    ("yarn", "test"),
    ("vitest",),
    ("jest",),
    ("python", "unittest"),
    ("python3", "unittest"),
    ("unittest",),
)

_TEST_VALUE_FLAGS = frozenset(
    {
        "-c",
        "-n",
        "-o",
        "-p",
        "-W",
        "--maxfail",
        "--tb",
        "--rootdir",
        "--confcutdir",
        "--basetemp",
        "--junitxml",
        "--durations",
        "--timeout",
        "--log-level",
        "--log-cli-level",
    }
)


def _strip_tool_prefix(sig: tuple[str, ...]) -> tuple[str, ...]:
    """Drop an optional outer tool wrapper name (e.g. ``('bash', 'pytest', ...)``)."""
    if len(sig) >= 2 and sig[0].lower() in ("bash", "shell", "command", "run"):
        return sig[1:]
    return sig


_SELECTIVE_FLAG = re.compile(
    r"(?<![\w-])(?:--co(?:llect-only)?|--fixtures|--setup-plan|--help|-h|--version|--no-run"
    r"|--list\w*|-list|--deselect|--ignore(?:-\w+)?|--skip|--exclude"
    r"|--testNamePattern|--testPathIgnorePatterns|-t)(?![\w-])"
    r"|(?<![\w-])-k"
    r"|\bpytest\b.*\s-m"
    r"|\bgo\s+test\b.*\s-run(?![\w-])",
    re.DOTALL,
)
"""Flags with which a test command runs no tests, or only some of the tests its targets hold."""

_SHELL_OPERATORS = frozenset({"|", "||", "&&", "&", ";", ">", ">>", ">&", "<", "<>"})
_SHELL_PIPE_OR_REDIR = frozenset({"|", ">", ">>", ">&", "<", "<>"})


def _shell_tokens(raw: str) -> list[str]:
    """Tokenize ``raw`` while splitting unquoted shell operators (``;``, ``|``, ``>``, ``&&``)."""
    try:
        lexer = shlex.shlex(raw, posix=True, punctuation_chars=";|>&<")
        lexer.whitespace_split = True
        return list(lexer)
    except ValueError:
        return raw.split()


def _test_core_tokens(
    action: str, *, stop_on: frozenset[str], reject_or: bool = False
) -> tuple[str, ...] | None:
    """Core positional tokens of the leading test command, dropping flags, values of known
    value-taking test flags, and trailing shell redirections/pipelines."""
    extracted = _extract_command(action)
    if extracted is None:
        return None
    tool, raw = extracted
    tokens = _shell_tokens(raw)
    if reject_or and "||" in tokens:
        return None
    leading: list[str] = []
    for tok in tokens:
        if tok in stop_on:
            # Drop the file-descriptor prefix in redirections such as `2>&1` or `2>/dev/null`.
            if leading and tok[0] in "><" and len(leading[-1]) == 1 and leading[-1].isdigit():
                leading.pop()
            break
        leading.append(tok)
    core: list[str] = []
    skip_next = False
    for tok in leading:
        if skip_next:
            skip_next = False
            continue
        if tok.startswith("-"):
            if tok in _TEST_VALUE_FLAGS:
                skip_next = True
            continue
        core.append(tok)
    if not core:
        return None
    return _strip_tool_prefix((tool, *core) if tool else tuple(core))


_FAILED_TEST = re.compile(
    r"\b(?:FAIL(?:ED)?|ERROR(?: collecting)?)\s+(\S+\.(?:py|[cm]?[jt]sx?)(?:::\S+)?)(?=\s|:|$)"
    r"|^(?:FAIL|ERROR): \S+ \((?:unittest\.loader\._FailedTest\.)?([\w.]+)\)"
    r"|^(\S+\.py)\s+[.sxfX]*[FE](?=[.sxfXFE\s]|$)",
    re.MULTILINE,
)
"""A failing test as pytest, jest, and vitest report it (path), or unittest (dotted name)."""

_TEST_FILE_EXT = re.compile(r"\.(?:py|[cm]?[jt]sx?)(?:::\S+)?$")
_PASSING_LINE = re.compile(r"^(?:PASS\s|ok\s|\S+\.py\s+[.sx]+\s*(?:\[.*?\])?\s*$)")


def _failed_tests(output: str) -> set[str]:
    return {p or u or prog for p, u, prog in _FAILED_TEST.findall(output)}


def _covers(target: str, test: str) -> bool:
    """Whether running ``target`` (a directory, file, module, or test id) runs ``test``."""
    test = test.removeprefix("./")
    if test == target:
        return True
    # Dotted module names (unittest) nest with "."; file/directory targets must not match
    # sibling files such as `tests/client.py` from directory target `tests/client/`.
    if "/" not in target and "/" not in test and not _TEST_FILE_EXT.search(test):
        return test.startswith(f"{target}.")
    return test.startswith((f"{target}/", f"{target}::", f"{target}["))


def _narrowed_targets(first: str, later: str) -> list[str]:
    """What ``later`` restricts the test run ``first`` to (``pytest`` -> ``pytest
    tests/test_client.py -q`` gives ``tests/test_client.py``); empty if it is no such rerun."""
    if _SELECTIVE_FLAG.search(later):
        return []
    a = _test_core_tokens(first, stop_on=_SHELL_PIPE_OR_REDIR)
    b = _test_core_tokens(later, stop_on=_SHELL_OPERATORS, reject_or=True)
    if a is None or b is None:
        return []
    if b[: len(a)] != a or not any(a[: len(runner)] == runner for runner in _TEST_RUNNERS):
        return []
    return [t for target in b[len(a) :] if (t := target.removeprefix("./").rstrip("/."))]


def _confirms_narrowed(failed: Step, rerun: Step) -> bool:
    """Whether a passing ``rerun`` of part of the ``failed`` test run covers what failed there:
    every failing test the output reports or, if it reports none in a known format, targets
    that the output all names. Passing other tests says nothing about the failure."""
    targets = _narrowed_targets(failed.action, rerun.action)
    if not targets or rerun.error or _failed_tests(rerun.observation):
        return False
    output = f"{failed.error or ''}\n{failed.observation}"
    if tests := _failed_tests(output):
        return all(any(_covers(target, test) for target in targets) for test in tests)
    # Exclude explicit passing-test lines so a passing file named in stdout cannot confirm a fix.
    diagnostic = "\n".join(
        line for line in output.splitlines() if not _PASSING_LINE.match(line.strip())
    )
    return all(re.search(rf"(?<![\w-]){re.escape(t)}(?![\w-])", diagnostic) for t in targets)


def _same_action(first: str, later: str) -> bool:
    if first.strip() == later.strip() and first.strip():
        return True
    sig_a, sig_b = _command_signature(first), _command_signature(later)
    return sig_a is not None and sig_a == sig_b


def _find_repairs(trajectory: Trajectory) -> list[_Repair]:
    steps = trajectory.steps
    repairs = []
    for i, error in trajectory.errors():
        later = range(i + 1, len(steps))
        rerun = next((j for j in later if _same_action(steps[i].action, steps[j].action)), None)
        narrowed = rerun is None
        if narrowed:
            # Only when the full run is never repeated does a run of the failing part stand in.
            rerun = next((j for j in later if _confirms_narrowed(steps[i], steps[j])), None)
        # A rerun that still fails is not a confirmed fix; an immediate rerun has no fix step.
        if rerun is None or steps[rerun].error or rerun == i + 1:
            continue
        between = range(i + 1, rerun)
        modifying = [
            k for k in between if not steps[k].error and modifies_environment(steps[k].action)
        ]
        # Part of a suite can pass alone with nothing repaired, so a change must come before it.
        if narrowed and not modifying:
            continue
        clean = [k for k in between if not steps[k].error]
        fix_step = modifying[-1] if modifying else (clean[-1] if clean else rerun - 1)
        repairs.append(_Repair(error_step=i, fix_step=fix_step, confirm_step=rerun, error=error))
    return repairs
