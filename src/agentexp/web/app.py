"""The web UI's JSON API and static page.

One library and one model per process, for a single local user: library operations run
under one lock (the SQLite store holds a single connection). Comparisons only consult the
library; experience is formed or changed only when the user asks to learn or maintain, and
batch evaluation runs on a fork."""

from __future__ import annotations

import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from agentexp.evaluation.downstream import EvalTask, compare_access
from agentexp.integrations.mcp_server import ExperienceTools
from agentexp.io.trajectories import from_anthropic_messages, from_openai_messages
from agentexp.library import ExperienceLibrary
from agentexp.llm.base import LLM
from agentexp.maintenance.policy import MaintenancePlan
from agentexp.model import Cost, ExperienceUnit, Trajectory, new_id
from agentexp.utilization import Context, SituatedGuidance, utility_gain
from agentexp.web import seed
from agentexp.web.agent import Answer, AnswerAgent

STATIC = Path(__file__).parent / "static"
MAX_SESSIONS = 200


# --- requests ---------------------------------------------------------------------------------


class ContextIn(BaseModel):
    executor: str | None = None
    role: str | None = None
    task_family: str | None = None
    permissions: list[str] | None = None
    tools: list[str] | None = None

    def context(self) -> Context:
        return Context(
            executor=self.executor or None,
            role=self.role or None,
            task_family=self.task_family or None,
            permissions=self.permissions,
            tools=self.tools,
        )


class CompareIn(ContextIn):
    task: str = Field(min_length=1)


class JudgeIn(BaseModel):
    compare_id: str
    side: Literal["left", "right"]
    success: bool | None = None
    feedback: str = ""
    auto: bool = False
    reference: str = ""


class LearnIn(BaseModel):
    compare_id: str
    maintain: bool = True


class TrajectoryIn(BaseModel):
    format: Literal["trajectory", "openai", "anthropic"] = "trajectory"
    content: str
    task: str | None = None
    outcome: Literal["success", "failure", "partial", "unknown"] = "unknown"
    feedback: str = ""
    task_family: str | None = None
    maintain: bool = True


class MaintainIn(BaseModel):
    dry_run: bool = True
    sweep: bool = True


class SearchIn(ContextIn):
    query: str = Field(min_length=1)


class EvalTaskIn(BaseModel):
    task: str = Field(min_length=1)
    reference: str = ""
    family: str | None = None


class EvalIn(BaseModel):
    tasks: list[EvalTaskIn] = Field(min_length=1, max_length=50)
    repeats: int = Field(default=1, ge=1, le=5)


# --- the app --------------------------------------------------------------------------------


def create_app(library: ExperienceLibrary, llm: LLM, *, provider: str | None = None):
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('The web UI needs: pip install "agentexp[ui]"') from exc

    app = FastAPI(title="AgentExp", docs_url="/api/docs", openapi_url="/api/openapi.json")
    lock = threading.RLock()
    agent = AnswerAgent(llm)
    tools = ExperienceTools(library, auto_maintain=False)
    sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def respond(data: Any) -> JSONResponse:
        return JSONResponse(_finite(data))

    def session(compare_id: str) -> dict[str, Any]:
        found = sessions.get(compare_id)
        if found is None:
            raise HTTPException(404, f"no comparison {compare_id}")
        return found

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/status")
    def status() -> JSONResponse:
        with lock:
            return respond(
                {
                    "llm": {
                        "provider": provider or getattr(llm, "name", None),
                        "model": agent.model,
                    },
                    "embedder": library.embedder.name,
                    "mechanism": library.mechanism.id,
                    "stats": library.stats(),
                    "costs": {k: v.model_dump() for k, v in library.costs().items()},
                }
            )

    @app.post("/api/seed")
    def load_examples() -> JSONResponse:
        with lock:
            formed = rejected = 0
            for trajectory in seed.trajectories():
                if library.store.get_trajectory(trajectory.id) is None:
                    result = library.form(trajectory)
                    formed += len(result.units)
                    rejected += len(result.rejected)
            plan = library.maintain()
            return respond({"formed": formed, "rejected": rejected, **_plan(plan)})

    @app.post("/api/compare")
    def compare(body: CompareIn) -> JSONResponse:
        context = body.context()
        with lock:
            inspection = library.inspect(body.task, context=context)
            guidance = library.utilize(
                body.task, context=context, task_family=body.task_family or None
            )
            event = library.store.get_usage(guidance.usage_id)
        left = agent.answer(body.task)
        right = agent.answer(body.task, guidance.render() or None)
        compare_id = new_id("cmp")
        sessions[compare_id] = {
            "task": body.task,
            "family": body.task_family or None,
            "answers": {"left": left, "right": right},
            "usage_id": guidance.usage_id,
            "supplied": guidance.unit_ids(),
            "judgements": {},
            "learned": False,
        }
        while len(sessions) > MAX_SESSIONS:
            sessions.popitem(last=False)
        return respond(
            {
                "id": compare_id,
                "task": body.task,
                "left": _answer(left),
                "right": {
                    **_answer(right),
                    "guidance": _guidance(guidance),
                    "consult_cost": event.cost.model_dump() if event and event.cost else None,
                    "funnel": {
                        "retrieved": len(event.retrieved) if event else 0,
                        "selected": len(event.selected) if event else 0,
                        "supplied": len(guidance.items),
                        "excluded": [
                            {"unit_id": uid, "reason": reason, "text": _text_of(library, uid)}
                            for uid, reason in inspection.selection.excluded
                        ],
                    },
                },
            }
        )

    @app.post("/api/judge")
    def judge(body: JudgeIn) -> JSONResponse:
        s = session(body.compare_id)
        answer: Answer = s["answers"][body.side]
        success, reason, source, cost = body.success, body.feedback, "human", Cost()
        if body.auto:
            verdict, cost = agent.judge(s["task"], answer.output, body.reference)
            if verdict is None:
                raise HTTPException(502, "the model gave no usable verdict")
            success, reason, source = verdict.success, verdict.reason, "model"
        if success is None:
            raise HTTPException(422, "give success or ask for an automatic verdict")
        s["judgements"][body.side] = {"success": success, "feedback": reason, "source": source}
        if body.side == "right" and s["usage_id"]:
            with lock:
                library.record_outcome(
                    s["usage_id"],
                    outcome="success" if success else "failure",
                    applied=s["supplied"],
                )
        return respond({"side": body.side, **s["judgements"][body.side], "cost": cost.model_dump()})

    @app.post("/api/learn")
    def learn(body: LearnIn) -> JSONResponse:
        s = session(body.compare_id)
        if s["learned"]:
            raise HTTPException(409, "already learned from this comparison")
        if not s["judgements"]:
            raise HTTPException(422, "judge at least one side first")
        formed: list[ExperienceUnit] = []
        rejected: list[dict[str, str]] = []
        with lock:
            for side in ("left", "right"):  # the right attempt is formed with the left in view
                judged = s["judgements"].get(side)
                if judged is None:
                    continue
                trajectory = agent.trajectory(
                    s["task"],
                    s["answers"][side],
                    "success" if judged["success"] else "failure",
                    feedback=judged["feedback"],
                    feedback_source=judged["source"],
                    task_family=s["family"],
                    attempt_group=body.compare_id,
                    tags=[f"web:{side}"],
                )
                if side == "right" and s["usage_id"]:
                    library.record_outcome(s["usage_id"], trajectory=trajectory)
                result = library.form(trajectory)
                formed += result.units
                rejected += [{"text": u.guidance_text(), "reason": r} for u, r in result.rejected]
            plan = library.maintain(formed, sweep=False) if body.maintain and formed else None
            s["learned"] = True
            return respond(
                {
                    "formed": [_summary(library.get(u.id) or u) for u in formed],
                    "rejected": rejected,
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.post("/api/trajectories")
    def add_trajectory(body: TrajectoryIn) -> JSONResponse:
        try:
            trajectory = _parse_trajectory(body)
        except (ValueError, TypeError) as exc:
            raise HTTPException(422, f"could not read the trajectory: {exc}") from exc
        with lock:
            result = library.form(trajectory)
            plan = library.maintain(result.units, sweep=False) if body.maintain else None
            return respond(
                {
                    "trajectory_id": trajectory.id,
                    "formed": [_summary(library.get(u.id) or u) for u in result.units],
                    "rejected": [
                        {"text": u.guidance_text(), "reason": r} for u, r in result.rejected
                    ],
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.get("/api/trajectories/{trajectory_id}")
    def get_trajectory(trajectory_id: str) -> JSONResponse:
        with lock:
            trajectory = library.store.get_trajectory(trajectory_id)
        if trajectory is None:
            raise HTTPException(404, f"no trajectory {trajectory_id}")
        return respond(trajectory.model_dump(mode="json"))

    @app.post("/api/maintain")
    def maintain(body: MaintainIn) -> JSONResponse:
        with lock:
            plan = library.maintain(dry_run=body.dry_run, sweep=body.sweep)
            return respond(_plan(plan))

    @app.get("/api/units")
    def units(
        status: str | None = None,
        form: str | None = None,
        family: str | None = None,
        q: str | None = None,
    ) -> JSONResponse:
        with lock:
            found = library.units(status=status or None, form=form or None)
        if family:
            found = [u for u in found if u.task_family == family]
        if q:
            needle = q.lower()
            found = [u for u in found if needle in u.guidance_text().lower()]
        found.sort(key=lambda u: u.updated_at, reverse=True)
        return respond([_summary(u) for u in found])

    @app.get("/api/units/{unit_id}")
    def unit(unit_id: str) -> JSONResponse:
        with lock:
            shown = tools.show(unit_id)
            if "error" in shown:
                raise HTTPException(404, shown["error"])
            u = library.get(unit_id)
            gain = library.utility_gain(unit_id)
            utility = library.utility(unit_id)
            shown["history"] = [
                {**h, "mechanism_id": r.mechanism_id}
                for h, r in zip(shown["history"], library.store.history(unit_id), strict=True)
            ]
            shown["keys"] = [{"kind": k.kind, "text": k.text} for k in library.store.keys(unit_id)]
            shown["gain"] = {
                "gain": gain.gain,
                "stderr": gain.stderr,
                "applied": gain.applied,
                "baseline": gain.baseline,
                "describe": gain.describe(),
            }
            shown["utility"] = {"mean": utility.mean, "observations": utility.observations}
            shown["evidence"] = [_evidence(library, e) for e in u.evidence]
            shown["text"] = u.guidance_text()
            shown["summary"] = _summary(u)
            return respond(shown)

    @app.get("/api/experience")
    def experience(
        status: str = "admitted",
        form: str | None = None,
        family: str | None = None,
        q: str | None = None,
        sort: Literal["reliability", "applied", "recent"] = "reliability",
    ) -> JSONResponse:
        """Distilled experience as cards, grouped by task family, with where each was
        distilled from and how it has been used."""
        with lock:
            found = library.units(status=status or None, form=form or None)
            if family:
                found = [u for u in found if (u.task_family or "") == family]
            if q:
                needle = q.lower()
                found = [u for u in found if needle in u.guidance_text().lower()]
            events = library.store.list_usage()
            trajectories: dict[str, Trajectory | None] = {}
            cards = [_card(library, u, events, trajectories) for u in found]
        key = {
            "reliability": lambda c: -c["reliability"],
            "applied": lambda c: -c["usage"]["applied"],
            "recent": lambda c: c["updated_at"],
        }[sort]
        cards.sort(key=key)
        if sort == "recent":
            cards.reverse()
        groups: dict[str, list[dict[str, Any]]] = {}
        for card in cards:
            groups.setdefault(card["task_family"] or "", []).append(card)
        return respond(
            {
                "overview": _overview(cards, trajectories),
                "groups": [
                    {"family": family or None, "units": units}
                    for family, units in sorted(groups.items(), key=lambda g: (-len(g[1]), g[0]))
                ],
            }
        )

    @app.post("/api/search")
    def search(body: SearchIn) -> JSONResponse:
        with lock:
            inspection = library.inspect(body.query, context=body.context())
        selection = inspection.selection
        selected = {s.unit.id: s for s in selection.items}
        excluded = dict(selection.excluded)
        return respond(
            {
                "query": inspection.query.model_dump(mode="json"),
                "decision": selection.decision,
                "reason": selection.reason,
                "explored": selection.explored,
                "candidates": [
                    {
                        **_summary(c.unit),
                        "score": c.score,
                        "source": c.source,
                        "outcome": "selected" if c.unit.id in selected else "excluded"
                        if c.unit.id in excluded else "not reached",
                        "selection_score": selected[c.unit.id].score
                        if c.unit.id in selected else None,
                        "why": excluded.get(c.unit.id),
                    }
                    for c in inspection.candidates
                ],
                "guidance": _guidance(inspection.guidance),
            }
        )

    @app.post("/api/eval")
    def evaluate(body: EvalIn) -> JSONResponse:
        references: dict[str, str] = {}
        tasks = []
        for i, t in enumerate(body.tasks):
            task_id = f"t{i + 1}"
            references[task_id] = t.reference
            tasks.append(EvalTask(t.task, family=t.family or None, id=task_id))

        def run(task: EvalTask, lib: ExperienceLibrary | None) -> Trajectory:
            guidance = lib.utilize(task.task, context=task.context) if lib is not None else None
            answer = agent.answer(task.task, guidance.render() if guidance else None)
            verdict, _ = agent.judge(task.task, answer.output, references[task.id])
            outcome = "unknown" if verdict is None else "success" if verdict.success else "failure"
            return agent.trajectory(task.task, answer, outcome, feedback_source="model")

        with lock:
            report = compare_access(run, library, tasks, repeats=body.repeats)
        texts = {t.id: t.task for t in tasks}
        transitions = report.transitions.model_dump()
        return respond(
            {
                "success": report.success.model_dump(),
                "transitions": {k: [texts[i] for i in v] for k, v in transitions.items()},
                "runs": [r.model_dump() | {"task": texts[r.task_id]} for r in report.runs],
                "cost_with": report.cost_with.model_dump(),
                "cost_without": report.cost_without.model_dump(),
                "preparation": report.preparation.model_dump(),
            }
        )

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


# --- views ----------------------------------------------------------------------------------


def _finite(value: Any) -> Any:
    """JSON has no infinity or NaN: a standard error over fewer than two pairs is unknown."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_finite(v) for v in value]
    return value


def _answer(answer: Answer) -> dict[str, Any]:
    return {
        "output": answer.output,
        "error": answer.error,
        "seconds": answer.seconds,
        "cost": answer.cost.model_dump(),
    }


def _summary(u: ExperienceUnit) -> dict[str, Any]:
    return {
        "id": u.id,
        "form": u.form,
        "status": u.status,
        "origin": u.origin,
        "text": u.guidance_text(),
        "when": u.conditions.when,
        "conditions": [c.model_dump() for c in u.conditions.items],
        "task_family": u.task_family,
        "reliability": u.reliability.mean,
        "check_level": u.reliability.check_level,
        "flags": u.flags,
        "version": u.version,
        "formed_by": u.formed_by,
        "updated_at": u.updated_at.isoformat(),
    }


def _card(
    library: ExperienceLibrary,
    u: ExperienceUnit,
    events: list,
    trajectories: dict[str, Trajectory | None],
) -> dict[str, Any]:
    """A unit as the experience page shows it: structured guidance, conditions, reliability,
    use, and the trajectory steps it was distilled from."""
    usage = {"supplied": 0, "applied": 0, "success": 0}
    for event in events:
        if u.id in event.supplied:
            usage["supplied"] += 1
        if u.id in (event.applied or []):
            usage["applied"] += 1
            usage["success"] += event.outcome == "success"
    gain = utility_gain(library.store, u.id, events=events)
    sources: dict[str, dict[str, Any]] = {}
    refs = [(e.trajectory_id, e.step_span, e.role, e.derived) for e in u.evidence]
    if u.guidance.kind == "precedent":
        refs.insert(0, (u.guidance.trajectory_id, u.guidance.step_span, "supports", False))
    for trajectory_id, span, role, derived in refs:
        if trajectory_id not in trajectories:
            trajectories[trajectory_id] = library.store.get_trajectory(trajectory_id)
        t = trajectories[trajectory_id]
        source = sources.setdefault(
            trajectory_id,
            {
                "trajectory_id": trajectory_id,
                "task": t.task if t else None,
                "outcome": t.outcome if t else None,
                "role": role,
                "derived": derived,
                "steps": [],
            },
        )
        if t is None:
            continue
        start, end = span if span else (0, len(t.steps) - 1)
        for index in range(max(0, start), min(end, len(t.steps) - 1) + 1):
            step = t.steps[index]
            entry = {"index": index, "action": step.action, "error": step.error}
            if entry not in source["steps"]:
                source["steps"].append(entry)
    return {
        **_summary(u),
        "guidance": u.guidance.model_dump(mode="json"),
        "types": list(u.types),
        "granularity": u.granularity,
        "lineage": u.lineage,
        "producers": u.producers,
        "usage": usage,
        "gain": gain.gain,
        "gain_stderr": gain.stderr if gain.gain is not None else None,
        "sources": list(sources.values()),
    }


def _overview(
    cards: list[dict[str, Any]], trajectories: dict[str, Trajectory | None]
) -> dict[str, Any]:
    def count(key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for card in cards:
            values = card[key] if isinstance(card[key], list) else [card[key]]
            for value in values:
                counts[str(value)] = counts.get(str(value), 0) + 1
        return counts

    return {
        "units": len(cards),
        "by_form": count("form"),
        "by_type": count("types"),
        "by_origin": count("origin"),
        "families": len({c["task_family"] for c in cards}),
        "trajectories": sum(1 for t in trajectories.values() if t is not None),
        "reliability": sum(c["reliability"] for c in cards) / len(cards) if cards else None,
        "applied": sum(c["usage"]["applied"] for c in cards),
    }


def _guidance(g: SituatedGuidance) -> dict[str, Any]:
    return {
        "decision": g.decision,
        "reason": g.reason,
        "rendered": g.render(),
        "items": [i.model_dump(mode="json") for i in g.items],
    }


def _plan(plan: MaintenancePlan) -> dict[str, Any]:
    return {
        "applied": plan.applied,
        "summary": plan.summary(),
        "decisions": [
            {
                "operation": d.operation,
                "unit_id": d.unit_id,
                "target_id": d.target_id,
                "check_level": d.check_level,
                "reason": d.reason,
            }
            for d in plan.decisions
        ],
        "notes": plan.notes,
        "cost": plan.cost.model_dump(),
    }


def _text_of(library: ExperienceLibrary, unit_id: str) -> str:
    unit = library.get(unit_id)
    return unit.guidance_text() if unit else ""


def _evidence(library: ExperienceLibrary, ref) -> dict[str, Any]:
    trajectory = library.store.get_trajectory(ref.trajectory_id)
    return {
        **ref.model_dump(mode="json"),
        "task": trajectory.task if trajectory else None,
        "outcome": trajectory.outcome if trajectory else None,
        "steps": [s.model_dump(mode="json") for s in trajectory.steps] if trajectory else [],
    }


def _parse_trajectory(body: TrajectoryIn) -> Trajectory:
    data = json.loads(body.content)
    if body.format == "trajectory":
        trajectory = Trajectory.model_validate(data)
    else:
        messages = data["messages"] if isinstance(data, dict) and "messages" in data else data
        convert = from_openai_messages if body.format == "openai" else from_anthropic_messages
        trajectory = convert(messages, task=body.task, outcome=body.outcome)
    updates: dict[str, Any] = {}
    if body.task:
        updates["task"] = body.task
    if body.outcome != "unknown":
        updates["outcome"] = body.outcome
    if body.task_family:
        updates["task_family"] = body.task_family
    if body.feedback.strip():
        from agentexp.model import Feedback

        updates["feedback"] = [
            *trajectory.feedback,
            Feedback(source="human", text=body.feedback.strip()),
        ]
    return trajectory.model_copy(update=updates) if updates else trajectory
