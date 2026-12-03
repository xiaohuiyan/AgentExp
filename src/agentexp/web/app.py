"""The web UI's JSON API and static page.

One library and one model per process, for a single local user: library operations run
under one lock (the SQLite store holds a single connection). Comparisons only consult the
library; experience is formed or changed only when the user asks to learn or maintain, and
batch evaluation runs on a fork."""

from __future__ import annotations

import base64
import binascii
import json
import math
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agentexp.cost import meter
from agentexp.evaluation.downstream import EvalTask, compare_access
from agentexp.evaluation.intrinsic import IntrinsicQualityEvaluator
from agentexp.evaluation.models import (
    ActionabilitySpec,
    AuditedClaim,
    CoherenceResult,
    CorrectnessClaimSpec,
    IntrinsicQualityReport,
    LabeledContext,
    RequirementSpec,
    UnitGroup,
    ValidityReference,
)
from agentexp.evaluation.repo_quality import candidate_groups
from agentexp.io.documents import (
    Document,
    DocumentError,
    document_info,
    fetch_url,
    read_bytes,
    read_text,
)
from agentexp.io.trajectories import from_anthropic_messages, from_openai_messages
from agentexp.library import REVIEWABLE, ExperienceLibrary
from agentexp.llm.base import LLM, complete, embedder_name
from agentexp.maintenance.policy import MaintenancePlan
from agentexp.model import Cost, ExperienceUnit, Status, Trajectory, new_id
from agentexp.utilization import Context, SituatedGuidance, utility_gain
from agentexp.web import seed
from agentexp.web.agent import Answer
from agentexp.web.settings import (
    EMBEDDER_KEYS,
    LLM_DEFAULTS,
    LLM_KEYS,
    Factory,
    Runtime,
    SettingsError,
    UISettings,
    apply_keys,
    build_llm,
    config_path,
    key_status,
    save_settings,
    temporary_keys,
)

STATIC = Path(__file__).parent / "static"
MAX_SESSIONS = 200
MAX_JOBS = 20
MAX_TEXT_CHARS = 2_000_000
MAX_FILE_BYTES = 20 * 1024 * 1024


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
    task_family: str | None = None
    """Overrides the family given with the task; the page suggests one from the supplied
    units, since experience formed without a family is never compared with its kin."""


class TrajectoryIn(BaseModel):
    format: Literal["trajectory", "openai", "anthropic"] = "trajectory"
    content: str
    task: str | None = None
    outcome: Literal["success", "failure", "partial", "unknown"] = "unknown"
    feedback: str = ""
    task_family: str | None = None
    maintain: bool = True


class DocumentIn(BaseModel):
    kind: Literal["text", "file", "url"] = "text"
    text: str = Field(default="", max_length=MAX_TEXT_CHARS)
    filename: str = ""
    data_base64: str = Field(default="", max_length=MAX_FILE_BYTES * 4 // 3 + 8)
    url: str = ""
    title: str = ""
    source: str = ""
    focus: str = ""
    task_family: str | None = None
    max_units: int = Field(default=12, ge=1, le=30)
    review: bool = True
    maintain: bool = True

    def read(self) -> Document:
        title = self.title.strip() or None
        source = self.source.strip() or None
        if self.kind == "url":
            if not self.url.strip():
                raise DocumentError("enter a URL")
            return fetch_url(self.url.strip(), title=title)
        if self.kind == "file":
            if not self.data_base64:
                raise DocumentError("choose a file")
            try:
                data = base64.b64decode(self.data_base64, validate=True)
            except (binascii.Error, ValueError) as exc:
                raise DocumentError("the file was not sent as base64") from exc
            return read_bytes(data, self.filename or "document.txt", title=title, source=source)
        return read_text(self.text, title=title, source=source)


class SettingsIn(BaseModel):
    settings: UISettings
    api_keys: dict[str, str] = Field(default_factory=dict)
    """Entered on the page; set in this process only and never returned or saved."""
    reindex: bool = False


class MaintainIn(BaseModel):
    dry_run: bool = True
    sweep: bool = True


class ReviewIn(BaseModel):
    unit_ids: list[str] = Field(default_factory=list)
    """Units to review; empty for every candidate, deferred, and admitted unit."""
    redo: bool = False
    limit: int | None = Field(default=None, ge=1, le=500)


class SearchIn(ContextIn):
    query: str = Field(min_length=1)


class EvalTaskIn(BaseModel):
    task: str = Field(min_length=1)
    reference: str = ""
    family: str | None = None


class EvalIn(BaseModel):
    tasks: list[EvalTaskIn] = Field(min_length=1, max_length=50)
    repeats: int = Field(default=1, ge=1, le=5)


class AuditReference(BaseModel):
    """The references the intrinsic quality audit (survey §7.2) compares experience against,
    declared beforehand and independently of the units: unit-level ones keyed by unit id. A
    question without a reference is not audited and the report says so."""

    model_config = ConfigDict(extra="forbid")

    correctness: dict[str, list[CorrectnessClaimSpec]] = Field(default_factory=dict)
    evidential_support: dict[str, list[AuditedClaim]] = Field(default_factory=dict)
    actionability: dict[str, ActionabilitySpec] = Field(default_factory=dict)
    applicability: dict[str, list[LabeledContext]] = Field(default_factory=dict)
    coverage: list[RequirementSpec] | None = None
    validity: ValidityReference | None = None
    coherence: list[UnitGroup] | None = None
    """Groups to check for conflicts; omitted, candidate pairs are found in the library."""


class AuditIn(BaseModel):
    reference: dict[str, Any] = Field(default_factory=dict)
    """An ``AuditReference`` as JSON. Validated in the endpoint: its models allow Python
    callables (test verifiers), which have no JSON schema."""
    coherence: bool = True
    use_llm: bool = False
    """Let the model judge what the deterministic checks leave open (one call per item)."""
    aces: bool = False
    """Add the ACES rubric to each actionability audit (one model call per unit)."""
    max_groups: int = Field(default=50, ge=1, le=1000)
    """With the model on, at most this many discovered coherence groups are judged."""


# --- the app --------------------------------------------------------------------------------


def create_app(
    library: ExperienceLibrary,
    llm: LLM,
    *,
    provider: str | None = None,
    settings: UISettings | None = None,
    factory: Factory | None = None,
    config_file: Path | None = None,
):
    """``settings`` describe how ``library`` and ``llm`` were made, and ``factory`` builds new
    ones from edited settings; without a factory the settings page is read-only."""
    try:
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError('The web UI needs: pip install "agentexp[ui]"') from exc

    app = FastAPI(title="AgentExp", docs_url="/api/docs", openapi_url="/api/openapi.json")
    lock = threading.RLock()
    rt = Runtime(library, llm, provider, settings or UISettings.describe(library, llm, provider))
    sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()
    jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()
    review_jobs: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def respond(data: Any) -> JSONResponse:
        return JSONResponse(_finite(data))

    def session(compare_id: str) -> dict[str, Any]:
        with lock:
            found = sessions.get(compare_id)
        if found is None:
            raise HTTPException(404, f"no comparison {compare_id}")
        return found

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    def settings_view() -> dict[str, Any]:
        db = rt.settings.db
        resolved = Path(db).expanduser().resolve() if db and db != ":memory:" else None
        return {
            "settings": rt.settings.model_dump(),
            "editable": factory is not None,
            "config_path": str(config_path(config_file)),
            "db_resolved": str(resolved) if resolved else db,
            "db_exists": bool(resolved and resolved.exists()),
            "keys": key_status(),
            "llm_providers": dict(LLM_KEYS),
            "llm_defaults": LLM_DEFAULTS,
            "embedder_providers": dict(EMBEDDER_KEYS),
        }

    @app.get("/api/settings")
    def get_settings() -> JSONResponse:
        with lock:
            return respond(settings_view())

    @app.post("/api/settings")
    def put_settings(body: SettingsIn) -> JSONResponse:
        """Open the library and model the settings name, then serve them. Comparisons of the
        previous library are dropped; a running evaluation keeps its own copy."""
        if factory is None:
            raise HTTPException(403, "settings are read-only when the app is embedded")
        try:
            apply_keys(body.api_keys)
            library, llm = factory(body.settings, body.reindex)
        except SettingsError as exc:
            message = _scrub(str(exc), body.api_keys)
            raise HTTPException(422, {"code": exc.code, "message": message}) from exc
        settings = body.settings.opened()
        with lock:
            old = rt.library
            rt.__init__(library, llm, settings.llm_provider, settings)
            sessions.clear()
            if old is not library:
                old.close()
        saved, note = None, None
        try:
            saved = str(save_settings(settings, config_file))
        except OSError as exc:  # served anyway; the page says it was not saved
            note = f"not saved: {exc}"
        with lock:
            return respond({**settings_view(), "saved_to": saved, "note": note})

    @app.post("/api/settings/test")
    def test_model(body: SettingsIn) -> JSONResponse:
        """One short call to the model the settings name, to check provider, model, and key."""
        try:
            with temporary_keys(body.api_keys):
                llm = build_llm(body.settings)
                started = time.perf_counter()
                try:
                    reply = complete(llm, "Reply with the single word OK.")
                except Exception as exc:  # provider errors: auth, network, unknown model
                    error = _scrub(f"{type(exc).__name__}: {exc}", body.api_keys)
                    return respond({"ok": False, "error": error[:500]})
        except SettingsError as exc:
            message = _scrub(str(exc), body.api_keys)
            raise HTTPException(422, {"code": exc.code, "message": message}) from exc
        return respond(
            {"ok": True, "reply": reply.strip()[:200], "seconds": time.perf_counter() - started}
        )

    @app.get("/api/status")
    def status() -> JSONResponse:
        with lock:
            return respond(
                {
                    "llm": {
                        "provider": rt.provider or getattr(rt.llm, "name", None),
                        "model": rt.agent.model,
                    },
                    "embedder": embedder_name(rt.library.embedder),
                    "mechanism": rt.library.mechanism.id,
                    "stats": rt.library.stats(),
                    "costs": {k: v.model_dump() for k, v in rt.library.costs().items()},
                }
            )

    @app.post("/api/seed")
    def load_examples() -> JSONResponse:
        with lock:
            formed = rejected = 0
            for trajectory in seed.trajectories():
                if rt.library.store.get_trajectory(trajectory.id) is None:
                    result = rt.library.form(trajectory)
                    formed += len(result.units)
                    rejected += len(result.rejected)
            plan = rt.library.maintain()
            return respond({"formed": formed, "rejected": rejected, **_plan(plan)})

    @app.post("/api/compare")
    def compare(body: CompareIn) -> JSONResponse:
        context = body.context()
        with lock:
            inspection = rt.library.inspect(body.task, context=context)
            guidance = rt.library.utilize(
                body.task, context=context, task_family=body.task_family or None
            )
            event = rt.library.store.get_usage(guidance.usage_id)
            supplied_units = [rt.library.get(i.unit_id) for i in guidance.items]
            suggested = body.task_family or _common_family([u for u in supplied_units if u])
            excluded = [
                {"unit_id": uid, "reason": reason, "text": _text_of(rt.library, uid)}
                for uid, reason in inspection.selection.excluded
            ]
            agent = rt.agent
        rendered_guidance = guidance.render() or None
        with ThreadPoolExecutor(max_workers=2) as pool:
            left_fut = pool.submit(agent.answer, body.task)
            right_fut = pool.submit(agent.answer, body.task, rendered_guidance)
            left = left_fut.result()
            right = right_fut.result()
        compare_id = new_id("cmp")
        with lock:
            sessions[compare_id] = {
                "task": body.task,
                "family": body.task_family or None,
                "answers": {"left": left, "right": right},
                "usage_id": guidance.usage_id,
                "supplied": guidance.unit_ids(),
                "judgements": {},
                "verdicts": {"left": {}, "right": {}},
                "learned": False,
            }
            while len(sessions) > MAX_SESSIONS:
                sessions.popitem(last=False)
        return respond(
            {
                "id": compare_id,
                "task": body.task,
                "suggested_family": suggested,
                "left": _answer(left),
                "right": {
                    **_answer(right),
                    "guidance": _guidance(guidance),
                    "consult_cost": event.cost.model_dump() if event and event.cost else None,
                    "funnel": {
                        "retrieved": len(event.retrieved) if event else 0,
                        "selected": len(event.selected) if event else 0,
                        "supplied": len(guidance.items),
                        "excluded": excluded,
                    },
                },
            }
        )

    @app.post("/api/judge")
    def judge(body: JudgeIn) -> JSONResponse:
        with lock:
            s = session(body.compare_id)
            answer: Answer = s["answers"][body.side]
            task = s["task"]
            agent = rt.agent
        success, reason, source, cost = body.success, body.feedback, "human", Cost()
        if body.auto:
            verdict, cost = agent.judge(task, answer.output, body.reference)
            if verdict is None:
                raise HTTPException(502, "the model gave no usable verdict")
            success, reason, source = verdict.success, verdict.reason, "model"
        if success is None:
            raise HTTPException(422, "give success or ask for an automatic verdict")
        with lock:
            s["judgements"][body.side] = {"success": success, "feedback": reason, "source": source}
            # A person and the model may disagree on the same answer; learning then proceeds on
            # the latest verdict, but the page flags it so the units can wait for review.
            verdicts = s["verdicts"][body.side]
            verdicts[source] = success
            s["judgements"][body.side]["conflict"] = len(set(verdicts.values())) > 1
            if body.side == "right" and s["usage_id"]:
                rt.library.record_outcome(
                    s["usage_id"],
                    outcome="success" if success else "failure",
                    applied=s["supplied"],
                )
            payload = {"side": body.side, **s["judgements"][body.side], "cost": cost.model_dump()}
        return respond(payload)

    @app.post("/api/learn")
    def learn(body: LearnIn) -> JSONResponse:
        formed: list[ExperienceUnit] = []
        rejected: list[dict[str, str]] = []
        with lock:
            s = session(body.compare_id)
            if s["learned"]:
                raise HTTPException(409, "already learned from this comparison")
            if not s["judgements"]:
                raise HTTPException(422, "judge at least one side first")
            for side in ("left", "right"):  # the right attempt is formed with the left in view
                judged = s["judgements"].get(side)
                if judged is None:
                    continue
                trajectory = rt.agent.trajectory(
                    s["task"],
                    s["answers"][side],
                    "success" if judged["success"] else "failure",
                    feedback=judged["feedback"],
                    feedback_source=judged["source"],
                    task_family=body.task_family or s["family"],
                    attempt_group=body.compare_id,
                    tags=[f"web:{side}"],
                )
                if side == "right" and s["usage_id"]:
                    rt.library.record_outcome(s["usage_id"], trajectory=trajectory)
                result = rt.library.form(trajectory)
                formed += result.units
                rejected += [{"text": u.guidance_text(), "reason": r} for u, r in result.rejected]
            plan = rt.library.maintain(formed, sweep=False) if body.maintain and formed else None
            s["learned"] = True
            return respond(
                {
                    "formed": [_summary(rt.library.get(u.id) or u) for u in formed],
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
            result = rt.library.form(trajectory)
            plan = rt.library.maintain(result.units, sweep=False) if body.maintain else None
            return respond(
                {
                    "trajectory_id": trajectory.id,
                    "formed": [_summary(rt.library.get(u.id) or u) for u in result.units],
                    "rejected": [
                        {"text": u.guidance_text(), "reason": r} for u, r in result.rejected
                    ],
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.post("/api/documents")
    def learn_from_document(body: DocumentIn) -> JSONResponse:
        """Theory learning: read an article or paper and form candidates from it."""
        try:
            document = body.read()  # fetching happens outside the library lock
        except DocumentError as exc:
            raise HTTPException(422, f"could not read the document: {exc}") from exc
        with lock:
            try:
                result = rt.library.learn_from_document(
                    document,
                    focus=body.focus,
                    task_family=body.task_family or None,
                    max_units=body.max_units,
                    review=body.review,
                )
            except DocumentError as exc:
                raise HTTPException(422, str(exc)) from exc
            formed = result.units
            plan = rt.library.maintain(formed, sweep=False) if body.maintain and formed else None
            reading = result.source
            return respond(
                {
                    "trajectory_id": reading.id if reading else None,
                    "document": {
                        "title": document.title,
                        "source": document.source,
                        "kind": document.kind,
                        "chars": len(document.text),
                        "passages": len(reading.steps) if reading else 0,
                    },
                    "formed": [
                        _summary(rt.library.get(u.id) or u)
                        | {"evidence": [_evidence(rt.library, e) for e in u.evidence]}
                        for u in formed
                    ],
                    "rejected": [
                        {"text": u.guidance_text(), "reason": r} for u, r in result.rejected
                    ],
                    "errors": result.errors,
                    "cost": result.cost.model_dump() if result.cost else None,
                    **(_plan(plan) if plan else {"decisions": [], "notes": []}),
                }
            )

    @app.get("/api/trajectories/{trajectory_id}")
    def get_trajectory(trajectory_id: str) -> JSONResponse:
        with lock:
            trajectory = rt.library.store.get_trajectory(trajectory_id)
        if trajectory is None:
            raise HTTPException(404, f"no trajectory {trajectory_id}")
        return respond(trajectory.model_dump(mode="json"))

    @app.post("/api/maintain")
    def maintain(body: MaintainIn) -> JSONResponse:
        with lock:
            plan = rt.library.maintain(dry_run=body.dry_run, sweep=body.sweep)
            return respond(_plan(plan))

    @app.post("/api/review")
    def review(body: ReviewIn) -> JSONResponse:
        """Score units already in the library and give feedback, one model call each. The lock
        is held per unit, so the page stays usable while a long run goes on."""
        with lock:
            if rt.library.llm is None:
                raise HTTPException(422, "reviewing needs a model; configure one in Settings")
            pool = (
                [u for u in (rt.library.get(i) for i in body.unit_ids) if u is not None]
                if body.unit_ids
                else rt.library.units(status=REVIEWABLE)
            )
        pool.sort(key=lambda u: u.created_at)
        todo = [u.id for u in pool if body.redo or u.review is None][: body.limit]
        reviewed: list[ExperienceUnit] = []
        errors: list[str] = []
        cost = Cost()
        for unit_id in todo:
            with lock:
                run = rt.library.review([unit_id], redo=True)
            reviewed += run.reviewed
            errors += run.errors
            cost = cost + (run.cost or Cost())
        return respond(
            {
                "reviewed": [_summary(u) for u in reviewed],
                "skipped": len(pool) - len(todo),
                "errors": errors,
                "cost": cost.model_dump(),
            }
        )

    @app.post("/api/review/jobs")
    def start_review_job(body: ReviewIn) -> JSONResponse:
        """Start reviewing units in the background; poll ``/api/review/jobs/{job_id}`` for
        progress."""
        with lock:
            if rt.library.llm is None:
                raise HTTPException(422, "reviewing needs a model; configure one in Settings")
            pool = (
                [u for u in (rt.library.get(i) for i in body.unit_ids) if u is not None]
                if body.unit_ids
                else rt.library.units(status=REVIEWABLE)
            )
            pool.sort(key=lambda u: u.created_at)
            todo = [u.id for u in pool if body.redo or u.review is None][: body.limit]
            skipped = len(pool) - len(todo)
            job_id = new_id("rev")
            job: dict[str, Any] = {
                "id": job_id,
                "status": "finished" if not todo else "running",
                "done": 0,
                "total": len(todo),
                "skipped": skipped,
                "reviewed": 0,
                "errors": [],
                "cost": Cost().model_dump(),
                "error": None,
            }
            review_jobs[job_id] = job
            while len(review_jobs) > MAX_JOBS:
                review_jobs.popitem(last=False)
            snapshot = dict(job)

        if not todo:
            return respond(snapshot)

        def work() -> None:
            reviewed_count = 0
            errors: list[str] = []
            cost = Cost()
            try:
                for unit_id in todo:
                    with lock:
                        run = rt.library.review([unit_id], redo=True)
                    reviewed_count += len(run.reviewed)
                    errors += run.errors
                    cost = cost + (run.cost or Cost())
                    with lock:
                        job["done"] += 1
                        job["reviewed"] = reviewed_count
                        job["errors"] = list(errors)
                        job["cost"] = cost.model_dump()
                with lock:
                    job["status"] = "finished"
            except Exception as exc:
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"

        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/review/jobs/{job_id}")
    def get_review_job(job_id: str) -> JSONResponse:
        with lock:
            job = review_jobs.get(job_id)
            if job is None:
                raise HTTPException(404, f"no review job {job_id}")
            return respond(dict(job))

    @app.get("/api/units")
    def units(
        status: str | None = None,
        form: str | None = None,
        family: str | None = None,
        q: str | None = None,
    ) -> JSONResponse:
        with lock:
            found = rt.library.units(status=status or None, form=form or None)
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
            shown = rt.tools.show(unit_id)
            if "error" in shown:
                raise HTTPException(404, shown["error"])
            u = rt.library.get(unit_id)
            gain = rt.library.utility_gain(unit_id)
            utility = rt.library.utility(unit_id)
            shown["history"] = [
                {**h, "mechanism_id": r.mechanism_id}
                for h, r in zip(shown["history"], rt.library.store.history(unit_id), strict=True)
            ]
            keys = rt.library.store.keys(unit_id)
            shown["keys"] = [{"kind": k.kind, "text": k.text} for k in keys]
            shown["gain"] = {
                "gain": gain.gain,
                "stderr": gain.stderr,
                "applied": gain.applied,
                "baseline": gain.baseline,
                "describe": gain.describe(),
            }
            shown["utility"] = {"mean": utility.mean, "observations": utility.observations}
            shown["evidence"] = [_evidence(rt.library, e) for e in u.evidence]
            shown["text"] = u.guidance_text()
            shown["summary"] = _summary(u)
            return respond(shown)

    @app.get("/api/experience")
    def experience(
        candidates: bool = False,
        form: str | None = None,
        family: str | None = None,
        q: str | None = None,
        sort: Literal["reliability", "review", "applied", "recent"] = "reliability",
    ) -> JSONResponse:
        """The experience overview: admitted units (and candidates, if asked) as cards,
        grouped by task family, with where each was distilled from and how it has been used.
        Units in any other status are listed by /api/units."""
        statuses: list[Status] = ["admitted", "candidate"] if candidates else ["admitted"]
        with lock:
            found = rt.library.units(status=statuses, form=form or None)
            if family:
                found = [u for u in found if (u.task_family or "") == family]
            if q:
                needle = q.lower()
                found = [u for u in found if needle in u.guidance_text().lower()]
            events = rt.library.store.list_usage()
            trajectories: dict[str, Trajectory | None] = {}
            cards = [_card(rt.library, u, events, trajectories) for u in found]
        key = {
            "reliability": lambda c: -c["reliability"],
            "review": lambda c: -(c["review"]["score"] if c["review"] else 0.0),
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
            inspection = rt.library.inspect(body.query, context=body.context())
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
        """Start a batch comparison in the background; poll ``/api/eval/{job}`` for progress.
        It runs on a copy taken under the lock, so the page stays usable meanwhile."""
        references: dict[str, str] = {}
        tasks = []
        for i, t in enumerate(body.tasks):
            task_id = f"t{i + 1}"
            references[task_id] = t.reference
            tasks.append(EvalTask(t.task, family=t.family or None, id=task_id))
        job_id = new_id("job")
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "done": 0,
            "total": len(tasks) * body.repeats * 2,
            "result": None,
            "error": None,
        }

        agent = rt.agent  # the job keeps the model it started with if settings change

        def run(task: EvalTask, lib: ExperienceLibrary | None) -> Trajectory:
            guidance = lib.utilize(task.task, context=task.context) if lib is not None else None
            answer = agent.answer(task.task, guidance.render() if guidance else None)
            verdict, _ = agent.judge(task.task, answer.output, references[task.id])
            outcome = "unknown" if verdict is None else "success" if verdict.success else "failure"
            with lock:
                job["done"] += 1
            return agent.trajectory(task.task, answer, outcome, feedback_source="model")

        def work() -> None:
            copy = None
            try:
                with lock:
                    copy = rt.library.fork()
                report = compare_access(run, copy, tasks, repeats=body.repeats)
                result = _report(report, {t.id: t.task for t in tasks})
                with lock:
                    job["result"] = result
                    job["status"] = "finished"
            except Exception as exc:  # reported to the page; the library is untouched
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                if copy is not None:
                    copy.close()

        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                jobs.popitem(last=False)
            snapshot = dict(job)
        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/eval/{job_id}")
    def evaluation(job_id: str) -> JSONResponse:
        with lock:
            job = jobs.get(job_id)
            if job is None:
                raise HTTPException(404, f"no evaluation {job_id}")
            return respond(dict(job))

    @app.get("/api/quality")
    def quality() -> JSONResponse:
        """The quality view's first part: the model's review scores over every candidate,
        deferred, and admitted unit. The second part, the audit against declared references,
        is ``/api/audit``."""
        with lock:
            return respond({"reviews": _review_summary(rt.library.units(status=REVIEWABLE))})

    last_coherence: dict[str, CoherenceResult] = {}

    @app.post("/api/audit")
    def audit(body: AuditIn) -> JSONResponse:
        """Start the intrinsic quality audit (survey §7.2) in the background; poll
        ``/api/audit/{job}``. Each question is audited only against the reference declared for
        it, and reported on its own. It runs on a copy, so the library is never changed."""
        try:
            reference = AuditReference.model_validate(body.reference)
        except ValidationError as exc:
            raise HTTPException(422, f"invalid reference: {_validation_message(exc)}") from exc
        unit_specs = {
            "correctness": reference.correctness,
            "evidential_support": reference.evidential_support,
            "actionability": reference.actionability,
            "applicability": reference.applicability,
        }
        with lock:
            if body.use_llm and rt.library.llm is None:
                raise HTTPException(422, "judging needs a model; configure one in Settings")
            unknown = sorted(
                {uid for specs in unit_specs.values() for uid in specs}
                - {u.id for u in rt.library.units()}
            )
            if unknown:
                raise HTTPException(422, f"invalid reference: no unit {', '.join(unknown)}")
            copy = rt.library.fork()
            db = rt.settings.db or ""
        groups = None
        discovered = 0
        if body.coherence:
            groups = reference.coherence
            if groups is None:
                groups = candidate_groups(copy.store)
                discovered = len(groups)
                if body.use_llm:
                    groups = groups[: body.max_groups]
        steps = sum(len(specs) for specs in unit_specs.values())
        steps += (reference.coverage is not None) + (reference.validity is not None)
        job_id = new_id("audit")
        job: dict[str, Any] = {
            "id": job_id,
            "status": "running",
            "done": 0,
            "total": steps + len(groups or []),
            "result": None,
            "error": None,
        }

        def step() -> None:
            with lock:
                job["done"] += 1

        def work() -> None:
            llm = copy.llm if body.use_llm else None
            evaluator = IntrinsicQualityEvaluator(copy.store, llm=llm)
            report = IntrinsicQualityReport()
            try:
                with meter() as metered:
                    for uid, claims in reference.correctness.items():
                        report.correctness[uid] = evaluator.correctness(uid, claims)
                        step()
                    for uid, claims in reference.evidential_support.items():
                        report.evidential_support[uid] = evaluator.evidential_support(uid, claims)
                        step()
                    for uid, spec in reference.actionability.items():
                        report.actionability[uid] = evaluator.actionability(
                            uid, spec, include_aces_rubric=body.aces and body.use_llm
                        )
                        step()
                    for uid, contexts in reference.applicability.items():
                        report.applicability[uid] = evaluator.applicability(uid, contexts)
                        step()
                    if reference.coverage is not None:
                        report.coverage = evaluator.coverage(reference.coverage)
                        step()
                    if reference.validity is not None:
                        report.validity = evaluator.validity(reference.validity)
                        step()
                    if groups is not None:
                        report.coherence = evaluator.coherence(groups, progress=step)
                        with lock:
                            before = last_coherence.get(db)
                            last_coherence[db] = report.coherence
                        # A revision audit compares like with like: the same scorer, and
                        # groups found the same way.
                        if before is not None and before.scorer == report.coherence.scorer:
                            report.coherence_revision = evaluator.coherence_revision(
                                before, report.coherence
                            )
                result = {
                    **_audit_view(report, copy),
                    "options": {
                        "use_llm": body.use_llm,
                        "aces": body.aces and body.use_llm,
                        "coherence": body.coherence,
                        "declared_groups": reference.coherence is not None,
                        "discovered_groups": discovered,
                    },
                    "cost": metered.cost.model_dump(),
                }
                with lock:
                    job["result"] = result
                    job["status"] = "finished"
            except Exception as exc:  # reported to the page; the library is untouched
                with lock:
                    job["status"] = "failed"
                    job["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                copy.close()

        with lock:
            jobs[job_id] = job
            while len(jobs) > MAX_JOBS:
                jobs.popitem(last=False)
            snapshot = dict(job)
        threading.Thread(target=work, name=job_id, daemon=True).start()
        return respond(snapshot)

    @app.get("/api/audit/{job_id}")
    def audit_job(job_id: str) -> JSONResponse:
        with lock:
            job = jobs.get(job_id)
            if job is None or not job_id.startswith("audit"):
                raise HTTPException(404, f"no audit {job_id}")
            return respond(dict(job))

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def _scrub(message: str, keys: dict[str, str]) -> str:
    """Provider errors may quote the key they were given; keys never go back to the page."""
    for value in keys.values():
        value = value.strip()
        if len(value) >= 4:
            message = message.replace(value, "****")
    return message


# --- views ----------------------------------------------------------------------------------


def _report(report, texts: dict[str, str]) -> dict[str, Any]:
    transitions = report.transitions.model_dump()
    return {
        "success": report.success.model_dump(),
        "transitions": {k: [texts[i] for i in v] for k, v in transitions.items()},
        "runs": [r.model_dump() | {"task": texts[r.task_id]} for r in report.runs],
        "cost_with": report.cost_with.model_dump(),
        "cost_without": report.cost_without.model_dump(),
        "preparation": report.preparation.model_dump(),
    }


def _validation_message(exc: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(str(p) for p in e['loc']) or 'reference'}: {e['msg']}" for e in exc.errors()
    )[:1000]


def _audit_view(report: IntrinsicQualityReport, library: ExperienceLibrary) -> dict[str, Any]:
    """The report with each result's rates (properties on the models) and the text and status
    of every unit it names, so the page can show what was audited."""
    data = _with_properties(report)
    ids: set[str] = set()
    for key in ("correctness", "evidential_support", "actionability", "applicability"):
        ids.update(data[key])
    if report.coverage:
        ids.update(i for v in report.coverage.verdicts for i in v.covering_unit_ids)
    if report.validity:
        ids.update(v.unit_id for v in report.validity.verdicts)
    if report.coherence:
        ids.update(i for v in report.coherence.verdicts for i in v.unit_ids)
    units = {}
    for uid in sorted(ids):
        u = library.get(uid)
        units[uid] = {"text": u.guidance_text(), "status": u.status} if u else None
    return {"report": data, "units": units}


def _with_properties(value: Any) -> Any:
    """A model as JSON with its computed properties (rates, P/R/F1) alongside its fields."""
    if isinstance(value, BaseModel):
        data = {name: _with_properties(getattr(value, name)) for name in type(value).model_fields}
        for cls in type(value).__mro__:
            if cls is BaseModel:
                break
            for name, attr in vars(cls).items():
                if isinstance(attr, property):
                    data[name] = getattr(value, name)
        return data
    if isinstance(value, dict):
        return {k: _with_properties(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_with_properties(v) for v in value]
    return value


def _common_family(units: list[ExperienceUnit]) -> str | None:
    """The task family most supplied units share, if at least half of them do."""
    counts: dict[str, int] = {}
    for u in units:
        if u.task_family:
            counts[u.task_family] = counts.get(u.task_family, 0) + 1
    if not counts:
        return None
    family, n = max(counts.items(), key=lambda kv: (kv[1], kv[0]))
    return family if 2 * n >= len(units) else None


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
        "source": u.source,
        "review": u.review.model_dump(mode="json") if u.review else None,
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
                "document": document_info(t) if t else None,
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

    reviewed = [c for c in cards if c["review"]]
    return {
        "units": len(cards),
        "by_form": count("form"),
        "by_type": count("types"),
        "by_origin": count("origin"),
        "families": len({c["task_family"] for c in cards}),
        "trajectories": sum(1 for t in trajectories.values() if t is not None),
        "reliability": sum(c["reliability"] for c in cards) / len(cards) if cards else None,
        "reviewed": len(reviewed),
        "review": sum(c["review"]["score"] for c in reviewed) / len(reviewed) if reviewed else None,
        "applied": sum(c["usage"]["applied"] for c in cards),
    }


def _review_summary(units: list[ExperienceUnit], lowest: int = 3) -> dict[str, Any]:
    """Review scores over the whole library (every live unit, whatever the page's filters):
    coverage, the mean, how the scores spread, the mean of each criterion, the mean per
    status, and the lowest-scored units, which are the first ones worth rewriting."""
    reviewed = [(u, u.review) for u in units if u.review is not None]

    def mean(values: list[float]) -> float | None:
        return sum(values) / len(values) if values else None

    bands = {"good": 0, "warn": 0, "bad": 0}  # >= 4, >= 3, below 3: as the page colours them
    criteria: dict[str, list[float]] = {}
    by_status: dict[str, list[float]] = {}
    for u, review in reviewed:
        bands["good" if review.score >= 4 else "warn" if review.score >= 3 else "bad"] += 1
        by_status.setdefault(u.status, []).append(review.score)
        for c in review.criteria:
            criteria.setdefault(c.criterion, []).append(c.score)
    worst = sorted(reviewed, key=lambda pair: (pair[1].score, pair[0].id))[:lowest]
    return {
        "units": len(units),
        "reviewed": len(reviewed),
        "score": mean([review.score for _, review in reviewed]),
        "bands": bands,
        "criteria": {name: mean(values) for name, values in criteria.items()},
        "by_status": {
            status: {"reviewed": len(values), "score": mean(values)}
            for status, values in by_status.items()
        },
        "lowest": [
            {
                "id": u.id,
                "status": u.status,
                "text": u.guidance_text(),
                "score": review.score,
                "feedback": review.feedback,
            }
            for u, review in worst
        ],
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
        "document": document_info(trajectory) if trajectory else None,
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
