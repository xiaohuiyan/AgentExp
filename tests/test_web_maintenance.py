"""Offline tests for the Web UI's experience maintenance endpoints:
dedup, conflicts, refine, merge, retire, and region distillation."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agentexp import ExperienceLibrary  # noqa: E402
from agentexp.llm.base import ScriptedLLM  # noqa: E402
from agentexp.model import (  # noqa: E402
    Condition,
    Conditions,
    EvidenceRef,
    ExperienceUnit,
    Lesson,
    Relation,
    Reliability,
    Step,
    Trajectory,
    UsageEvent,
)
from agentexp.organization import index_unit  # noqa: E402
from agentexp.web import create_app  # noqa: E402


def _scripted_reply(prompt: str) -> str:
    if "prescribe conflicting actions" in prompt:
        return json.dumps({"status": "conflict", "reason": "contradictory directives"})
    if "Refine the following experience unit" in prompt:
        return json.dumps(
            {
                "title": "Refined guidance title",
                "text": "Always check pyproject.toml before installing missing packages.",
                "analysis": "Avoids installing wrong PyPI package names.",
                "decision_guide": "Check declared dependencies first.",
                "when": "When pytest raises ModuleNotFoundError in a Python project",
                "conditions": [
                    {
                        "kind": "environment",
                        "statement": "Project has pyproject.toml",
                        "essential": True,
                        "key": None,
                        "excludes": False,
                    }
                ],
                "summary": "Narrowed scope to Python projects with pyproject.toml",
            }
        )
    if "Merge the following related experience units" in prompt:
        return json.dumps(
            {
                "title": "Unified dependency install rule",
                "text": "Read pyproject.toml and run pip install -e . to install declared dependencies.",
                "analysis": "Installs exact versions declared by the project.",
                "decision_guide": "Prefer editable install over ad-hoc pip install.",
                "when": "When tests fail with ModuleNotFoundError",
                "conditions": [],
                "summary": "Combined both dependency installation lessons into one rule",
            }
        )
    if "These experience units of one task family overlap" in prompt:
        # Extract original unit ids from prompt ("- id unit_...")
        ids = []
        for line in prompt.splitlines():
            s = line.strip()
            if s.startswith("- id "):
                ids.append(s.split()[2])
        return json.dumps(
            {
                "units": [
                    {
                        "title": "Distilled pytest dependency rule",
                        "text": "Install declared project dependencies with pip install -e .",
                        "analysis": "Covers missing test imports.",
                        "decision_guide": "Check pyproject.toml first.",
                        "when": "When pytest fails with ModuleNotFoundError",
                        "conditions": [],
                    }
                ],
                "conditions": [],
                "sources": {uid: [0] for uid in ids},
            }
        )
    return json.dumps({"verdict": "unrelated", "reason": "default"})


def _add_unit(
    lib: ExperienceLibrary,
    *,
    text: str,
    title: str = "",
    when: str = "When pytest fails with ModuleNotFoundError",
    status: str = "admitted",
    family: str = "python-test-repair",
    alpha: float = 3.0,
    beta: float = 1.0,
    trajectory: Trajectory | None = None,
    conditions: list[Condition] | None = None,
) -> ExperienceUnit:
    evidence = []
    if trajectory is not None:
        if lib.store.get_trajectory(trajectory.id) is None:
            lib.store.put_trajectory(trajectory)
        evidence = [EvidenceRef(trajectory_id=trajectory.id, step_span=(0, 0), role="supports")]
    unit = ExperienceUnit(
        title=title or text[:40],
        guidance=Lesson(text=text),
        conditions=Conditions(when=when, items=conditions or []),
        evidence=evidence,
        reliability=Reliability(alpha=alpha, beta=beta),
        status=status,
        origin="human_authored" if not evidence else "agent_formed",
        task_family=family,
    )
    stored = lib.store.put_unit(unit, operation="insert", reason="test fixture")
    if status == "admitted":
        index_unit(lib.store, lib.embedder, stored)
    return stored


@pytest.fixture
def lib():
    return ExperienceLibrary.open(":memory:")


@pytest.fixture
def client(lib):
    return TestClient(create_app(lib, ScriptedLLM(_scripted_reply), provider="scripted"))


def test_maintenance_menu_and_static_js_served(client):
    html = client.get("/").text
    for tab in ("dedup", "conflicts", "refine", "merge", "retire", "distill"):
        assert f'data-tab="{tab}"' in html
        assert f'id="tab-{tab}"' in html
    assert client.get("/static/maintenance.js").status_code == 200


def test_dedup_scan_and_apply(client, lib):
    u1 = _add_unit(lib, text="Run pip install -e . to install declared dependencies from pyproject.toml")
    u2 = _add_unit(lib, text="Run pip install -e . to install declared dependencies from pyproject.toml!")
    cand = _add_unit(
        lib,
        text="Run pip install -e . to install declared dependencies from pyproject.toml",
        status="candidate",
    )

    scan = client.post("/api/maintenance/dedup/scan", json={"threshold": 0.8}).json()
    assert scan["mode"] == "lexical"
    assert len(scan["pairs"]) >= 2

    # Apply one merge and one absorb
    ops = [
        {"operation": p["operation"], "unit_id": p["loser"]["id"], "target_id": p["survivor"]["id"]}
        for p in scan["pairs"]
    ]
    res = client.post("/api/maintenance/dedup/apply", json={"pairs": ops}).json()
    assert res["applied"] is True
    assert res["count"] >= 2
    assert lib.get(cand.id).status == "rejected"
    assert {lib.get(u1.id).status, lib.get(u2.id).status} == {"admitted", "retired"}


def test_dedup_scan_lexical_bounds_match_full_similarity():
    from difflib import SequenceMatcher

    from agentexp.text import content_words
    from agentexp.web.maintenance import _LexicalText

    def full_similarity(a: str, b: str) -> float:  # the unbounded definition
        wa, wb = set(content_words(a)), set(content_words(b))
        jaccard = len(wa & wb) / len(wa | wb) if (wa and wb) else 0.0
        return 0.5 * jaccard + 0.5 * SequenceMatcher(None, a.lower(), b.lower()).ratio()

    texts = [
        "Run pip install -e . to install declared dependencies from pyproject.toml",
        "Run pip install -e . to install the declared dependencies in pyproject.toml",
        "Check the lock file before upgrading packages",
        "运行 pip install -e . 安装 pyproject.toml 中声明的依赖",
        "运行 pip install -e . 安装声明的依赖",
        "",
    ]
    for a in texts:
        for b in texts:
            full = full_similarity(a, b)
            for floor in (0.0, 0.5, 0.85):
                bounded = _LexicalText(b).similarity(_LexicalText(a), floor=floor)
                if full >= floor:
                    assert bounded == pytest.approx(full)
                else:
                    assert bounded < floor


def test_dedup_scan_vector_mode_batches_embeddings():
    from helpers import FakeEmbedder

    class CountingEmbedder(FakeEmbedder):
        calls = 0

        def embed(self, texts):
            CountingEmbedder.calls += 1
            return super().embed(texts)

    embedder = CountingEmbedder()
    lib = ExperienceLibrary.open(":memory:", embedder=embedder)
    text = "Run pip install -e . to install declared dependencies from pyproject.toml"
    a = _add_unit(lib, text=text)
    b = _add_unit(lib, text=text + " now")
    other = _add_unit(lib, text="Pin the numpy version when the ABI changes")
    for i in range(12):
        _add_unit(lib, text=f"{text} variant {i}", status="candidate")
    client = TestClient(create_app(lib, ScriptedLLM(_scripted_reply), provider="scripted"))

    CountingEmbedder.calls = 0
    scan = client.post("/api/maintenance/dedup/scan", json={"threshold": 0.8}).json()
    assert scan["mode"] == "vector"
    assert CountingEmbedder.calls == 2  # 12 unindexed candidates, in batches of 10
    merges = [p for p in scan["pairs"] if p["operation"] == "merge"]
    assert [{p["loser"]["id"], p["survivor"]["id"]} for p in merges] == [{a.id, b.id}]
    absorbs = [p for p in scan["pairs"] if p["operation"] == "absorb"]
    assert len(absorbs) == 12
    assert all(p["survivor"]["id"] in {a.id, b.id} for p in absorbs)
    assert other.id not in {p["survivor"]["id"] for p in scan["pairs"]}
    sims = [p["similarity"] for p in scan["pairs"]]
    assert sims == sorted(sims, reverse=True)


def test_conflicts_scan_and_resolve(client, lib):
    a = _add_unit(lib, text="Always run pip install --no-deps to avoid upgrades.")
    b = _add_unit(lib, text="Always run pip install -e . with full dependency resolution.")

    # Without LLM, overlapping conditions are returned as compatible
    scan = client.post("/api/maintenance/conflicts/scan", json={"use_llm": False}).json()
    assert scan["checked"] == 1
    assert scan["conflicting"] == 0

    # With LLM, scripted judge flags them as conflicting
    scan_llm = client.post("/api/maintenance/conflicts/scan", json={"use_llm": True}).json()
    assert scan_llm["conflicting"] == 1

    # Mark explicit conflict relation
    r1 = client.post(
        "/api/maintenance/conflicts/resolve",
        json={"action": "mark_conflict", "unit_ids": [a.id, b.id], "reason": "contradictory"},
    )
    assert r1.status_code == 200
    assert client.post("/api/maintenance/conflicts/scan", json={"use_llm": False}).json()["conflicting"] == 1

    # Mark alternative clears conflict
    r2 = client.post(
        "/api/maintenance/conflicts/resolve",
        json={"action": "mark_alternative", "unit_ids": [a.id, b.id]},
    )
    assert r2.status_code == 200
    assert client.post("/api/maintenance/conflicts/scan", json={"use_llm": False}).json()["conflicting"] == 0

    # Retire one side
    r3 = client.post(
        "/api/maintenance/conflicts/resolve",
        json={"action": "retire_unit", "unit_ids": [a.id, b.id], "retire_id": a.id},
    )
    assert r3.status_code == 200
    assert lib.get(a.id).status == "retired"


def test_refine_candidates_propose_and_apply(client, lib):
    u = _add_unit(lib, text="Install yaml package directly when pytest fails.")
    cand_resp = client.get("/api/maintenance/refine/candidates").json()
    assert any(item["id"] == u.id for item in cand_resp["units"])

    # LLM proposal
    prop = client.post(
        "/api/maintenance/refine/unit",
        json={"unit_id": u.id, "mode": "propose", "feedback": "Mention pyproject.toml"},
    ).json()
    assert "pyproject.toml" in prop["proposal"]["text"]

    # Apply refinement
    applied = client.post(
        "/api/maintenance/refine/unit",
        json={
            "unit_id": u.id,
            "mode": "apply",
            "title": prop["proposal"]["title"],
            "text": prop["proposal"]["text"],
            "when": prop["proposal"]["when"],
            "conditions": prop["proposal"]["conditions"],
            "reason": "refined in test",
        },
    ).json()
    assert applied["unit"]["version"] == 2
    assert "pyproject.toml" in lib.get(u.id).guidance_text()

    # Auto refinement dry run
    auto = client.post("/api/maintenance/refine/auto", json={"dry_run": True}).json()
    assert auto["applied"] is False


def test_merge_absorb_and_llm(client, lib):
    u1 = _add_unit(lib, text="Check pyproject.toml for declared packages.")
    u2 = _add_unit(lib, text="Run pip install -e . after reading pyproject.toml.")

    # Absorb preview & apply
    prev = client.post(
        "/api/maintenance/merge/preview",
        json={"unit_ids": [u1.id, u2.id], "mode": "absorb", "survivor_id": u1.id},
    ).json()
    assert prev["survivor"]["id"] == u1.id

    res = client.post(
        "/api/maintenance/merge/apply",
        json={"unit_ids": [u1.id, u2.id], "mode": "absorb", "survivor_id": u1.id},
    ).json()
    assert res["applied"] is True
    assert lib.get(u2.id).status == "retired"

    # LLM synthesis preview & apply
    u3 = _add_unit(lib, text="Avoid hardcoding dependency versions when fixing test imports.")
    prev_llm = client.post(
        "/api/maintenance/merge/preview",
        json={"unit_ids": [u1.id, u3.id], "mode": "llm"},
    ).json()
    assert prev_llm["mode"] == "llm"
    p = prev_llm["proposal"]
    res_llm = client.post(
        "/api/maintenance/merge/apply",
        json={
            "unit_ids": [u1.id, u3.id],
            "mode": "llm",
            "title": p["title"],
            "text": p["text"],
            "when": p["when"],
            "analysis": p["analysis"],
            "decision_guide": p["decision_guide"],
            "conditions": p["conditions"],
        },
    ).json()
    assert res_llm["applied"] is True
    assert lib.get(u1.id).status == "retired"
    assert lib.get(u3.id).status == "retired"
    assert lib.get(res_llm["survivor"]["id"]).status == "admitted"


def test_retire_scan_apply_restore_and_purge(client, lib):
    bad = _add_unit(lib, text="Wrap failing imports in try/except.", alpha=1.0, beta=9.0)
    good = _add_unit(lib, text="Install declared dependencies.", alpha=8.0, beta=1.0)

    scan = client.post(
        "/api/maintenance/retire/scan",
        json={"retire_below": 0.3, "min_observations": 5},
    ).json()
    rec_ids = {r["unit"]["id"] for r in scan["recommended"]}
    assert bad.id in rec_ids
    assert good.id not in rec_ids

    # Apply retirement
    applied = client.post("/api/maintenance/retire/apply", json={"unit_ids": [bad.id]}).json()
    assert applied["count"] == 1
    assert lib.get(bad.id).status == "retired"

    # Restore retired unit
    restored = client.post("/api/maintenance/retire/restore", json={"unit_id": bad.id}).json()
    assert restored["unit"]["status"] == "admitted"

    # Retire again and permanently purge
    client.post("/api/maintenance/retire/apply", json={"unit_ids": [bad.id]})
    purged = client.post("/api/maintenance/retire/purge", json={"unit_id": bad.id}).json()
    assert purged["purged"] == bad.id
    assert lib.get(bad.id) is None


def test_distill_regions_propose_apply_and_rollback(client, lib):
    traj = Trajectory(
        task="Fix pytest ModuleNotFoundError: No module named 'yaml'",
        steps=[Step(action="pip install -e .", observation="tests pass")],
        outcome="success",
        task_family="python-test-repair",
    )
    u1 = _add_unit(
        lib,
        text="When pytest fails with missing yaml, inspect pyproject.toml and run pip install -e .",
        trajectory=traj,
    )
    u2 = _add_unit(
        lib,
        text="When pytest fails with missing requests, inspect pyproject.toml and install editable package.",
        trajectory=traj,
    )
    u3 = _add_unit(
        lib,
        text="When pytest fails with missing stripe, check pyproject.toml before running pip install -e .",
        trajectory=traj,
    )
    # Link them into a region and record usage so coverage check has a task
    lib.store.add_relation(Relation(type="similar_to", src=u1.id, dst=u2.id, check="declared"))
    lib.store.add_relation(Relation(type="similar_to", src=u2.id, dst=u3.id, check="declared"))
    lib.store.put_usage(
        UsageEvent(
            task="pytest fails with ModuleNotFoundError: No module named 'yaml'",
            supplied=[u1.id, u2.id],
            applied=[u1.id],
            outcome="success",
        )
    )

    regions_resp = client.get("/api/maintenance/distill/regions").json()
    assert len(regions_resp["candidates"]) == 1
    reg_ids = regions_resp["candidates"][0]["unit_ids"]

    prop = client.post("/api/maintenance/distill/propose", json={"unit_ids": reg_ids}).json()
    assert prop["ok"] is True
    assert len(prop["proposal"]["units"]) == 1

    applied = client.post("/api/maintenance/distill/apply", json={"unit_ids": reg_ids}).json()
    assert applied["applied"] is True
    assert all(lib.get(uid).status == "retired" for uid in reg_ids)

    # Check history & rollback
    regions_after = client.get("/api/maintenance/distill/regions").json()
    assert len(regions_after["history"]) == 1
    region_id = regions_after["history"][0]["region_id"]
    rb = client.post("/api/maintenance/distill/rollback", json={"region_id": region_id}).json()
    assert rb["rolled_back"] == region_id
    assert all(lib.get(uid).status == "admitted" for uid in reg_ids)


def test_batch_admit_candidates(client, lib):
    p1 = lib.create_project("Alpha")
    p2 = lib.create_project("Beta")
    traj = Trajectory(
        task="Run tests in CI",
        steps=[Step(action="pytest", observation="ok")],
        outcome="success",
    )
    c1 = _add_unit(
        lib,
        text="Check pyproject.toml before installing missing packages.",
        status="candidate",
        trajectory=traj,
    )
    c2 = _add_unit(
        lib,
        text="Pin Ruff version in CI to avoid unexpected lint failures.",
        status="candidate",
        trajectory=traj,
    )
    c3 = _add_unit(
        lib,
        text="Use SQLite WAL mode when multiple readers access the store.",
        status="candidate",
        trajectory=traj,
    )
    lib.store.put_unit(c1.model_copy(update={"project": p1.id}))
    lib.store.put_unit(c2.model_copy(update={"project": p1.id}))
    lib.store.put_unit(c3.model_copy(update={"project": p2.id}))

    # Admit only project Alpha in batches of 1
    r1 = client.post(
        "/api/maintenance/admit",
        json={"project": p1.id, "batch_size": 1},
    ).json()
    assert r1["error"] is None
    assert r1["total"] == 2
    assert r1["processed"] == 2
    assert r1["remaining"] == 0
    assert r1["summary"].get("admit") == 2
    assert lib.get(c1.id).status == "admitted"
    assert lib.get(c2.id).status == "admitted"
    assert lib.get(c3.id).status == "candidate"

    # Admit remaining candidates across all projects
    r2 = client.post("/api/maintenance/admit", json={"batch_size": 50}).json()
    assert r2["error"] is None
    assert r2["total"] == 1
    assert r2["processed"] == 1
    assert r2["remaining"] == 0
    assert r2["summary"].get("admit") == 1
    assert lib.get(c3.id).status == "admitted"

    # Nothing left to admit
    r3 = client.post("/api/maintenance/admit", json={}).json()
    assert r3["total"] == 0
    assert r3["processed"] == 0
    assert r3["remaining"] == 0


def test_quality_lists_units_with_issues_and_refine_opens_any_unit(client, lib):
    bad = _add_unit(lib, text="Install yaml package directly when pytest fails.", alpha=1, beta=6)
    candidate = _add_unit(lib, text="Check the lock file first.", status="candidate")

    quality = client.get("/api/quality").json()
    health = quality["health"]
    assert health["units"] == 2 and health["reviewed"] == 0 and health["with_issues"] == 1
    assert health["unchecked"] == 1 and health["kinds"]["low_reliability"] == 1
    [item] = quality["issues"]
    assert item["id"] == bad.id and item["severity"] == "medium" and item["score"] is None
    assert [i["kind"] for i in item["issues"]] == ["low_reliability"]
    assert client.get("/api/quality?project=nope").json()["health"]["units"] == 0

    brief = client.get(f"/api/maintenance/refine/unit/{candidate.id}").json()["unit"]
    assert brief["id"] == candidate.id and brief["status"] == "candidate"
    assert client.get("/api/maintenance/refine/unit/exp_nope").status_code == 404


def test_refine_preserves_procedure_and_precedent_and_skips_indexing_candidates(client, lib):
    from agentexp.model import Precedent, Procedure

    traj = lib.add_trajectory(
        Trajectory(
            task="Fix missing dependency",
            steps=[Step(action="pip install -e .", observation="ok")],
            outcome="success",
        )
    )
    proc = lib.store.put_unit(
        ExperienceUnit(
            goal="Install project dependencies",
            guidance=Procedure(
                name="install_editable",
                description="Install package in editable mode.",
                steps=["inspect pyproject.toml", "pip install -e ."],
                params={"pkg": "package root"},
                analysis="Editable install wires local package metadata.",
                decision_guide="Run inside active virtualenv.",
            ),
            conditions=Conditions(when="When pytest raises ModuleNotFoundError"),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0))],
            status="admitted",
        ),
        operation="insert",
    )
    index_unit(lib.store, lib.embedder, proc)

    brief = client.get(f"/api/maintenance/refine/unit/{proc.id}").json()["unit"]
    assert brief["directive"] == "Install package in editable mode."
    assert brief["steps"] == ["inspect pyproject.toml", "pip install -e ."]
    assert brief["analysis"] == "Editable install wires local package metadata."
    assert brief["decision_guide"] == "Run inside active virtualenv."

    res_proc = client.post(
        "/api/maintenance/refine/unit",
        json={
            "unit_id": proc.id,
            "mode": "apply",
            "text": "Install declared dependencies in editable mode.",
            "steps": ["read pyproject.toml", "uv pip install -e .", "pytest -q"],
        },
    )
    assert res_proc.status_code == 200
    updated_proc = lib.get(proc.id)
    assert isinstance(updated_proc.guidance, Procedure)
    assert updated_proc.guidance.name == "install_editable"
    assert updated_proc.guidance.params == {"pkg": "package root"}
    assert updated_proc.guidance.steps == ["read pyproject.toml", "uv pip install -e .", "pytest -q"]
    assert updated_proc.guidance.analysis == "Editable install wires local package metadata."

    prec = lib.store.put_unit(
        ExperienceUnit(
            goal="Recover from missing import",
            guidance=Precedent(
                trajectory_id=traj.id,
                step_span=(0, 0),
                summary="Original precedent summary.",
            ),
            conditions=Conditions(when="When similar import errors occur"),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0))],
            status="admitted",
        ),
        operation="insert",
    )
    index_unit(lib.store, lib.embedder, prec)
    res_prec = client.post(
        "/api/maintenance/refine/unit",
        json={"unit_id": prec.id, "mode": "apply", "text": "Refined precedent summary."},
    )
    assert res_prec.status_code == 200
    updated_prec = lib.get(prec.id)
    assert isinstance(updated_prec.guidance, Precedent)
    assert updated_prec.guidance.trajectory_id == traj.id
    assert updated_prec.guidance.summary == "Refined precedent summary."

    cand = _add_unit(lib, text="Draft candidate note.", status="candidate")
    assert lib.store.keys(cand.id) == []
    res_cand = client.post(
        "/api/maintenance/refine/unit",
        json={"unit_id": cand.id, "mode": "apply", "text": "Refined candidate note."},
    )
    assert res_cand.status_code == 200
    assert lib.get(cand.id).status == "candidate"
    assert lib.store.keys(cand.id) == []

    bad_when = client.post(
        "/api/maintenance/refine/unit",
        json={"unit_id": cand.id, "mode": "apply", "text": "Valid text", "when": "   "},
    )
    assert bad_when.status_code == 422


def test_llm_merge_preserves_procedures_cleans_retired_keys_and_keeps_doc_provenance(client, lib):
    from agentexp.formation.document import NOT_OBSERVED
    from agentexp.model import Procedure
    from agentexp.utilization.selection import evidence_basis

    traj = lib.add_trajectory(
        Trajectory(
            task="Deploy web service",
            steps=[Step(action="deploy", observation="ok")],
            outcome="success",
        )
    )
    p1 = lib.store.put_unit(
        ExperienceUnit(
            goal="Deploy service safely",
            guidance=Procedure(
                name="deploy_v1",
                description="Deploy service.",
                steps=["run migrations", "push release"],
                params={"env": "target environment"},
            ),
            conditions=Conditions(when="When deploying web service"),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0))],
            status="admitted",
        ),
        operation="insert",
    )
    p2 = lib.store.put_unit(
        ExperienceUnit(
            goal="Deploy service safely",
            guidance=Procedure(
                name="deploy_v2",
                description="Deploy and verify service.",
                steps=["run migrations", "push release", "check health"],
            ),
            conditions=Conditions(when="When deploying web service"),
            evidence=[EvidenceRef(trajectory_id=traj.id, step_span=(0, 0))],
            status="admitted",
        ),
        operation="insert",
    )
    dep = _add_unit(lib, text="Post-deploy smoke check.")
    lib.store.add_relation(Relation(type="requires", src=dep.id, dst=p1.id))
    index_unit(lib.store, lib.embedder, p1)
    index_unit(lib.store, lib.embedder, p2)
    assert lib.store.keys(p1.id) and lib.store.keys(p2.id)

    merged_proc = client.post(
        "/api/maintenance/merge/apply",
        json={
            "unit_ids": [p1.id, p2.id],
            "mode": "llm",
            "title": "Unified deploy procedure",
            "text": "Run migrations, push release, and verify health.",
            "steps": ["run migrations", "push release", "verify health"],
            "when": "When deploying web service",
            "analysis": "Prevents schema drift during deploys.",
        },
    )
    assert merged_proc.status_code == 200
    survivor = lib.get(merged_proc.json()["survivor"]["id"])
    assert isinstance(survivor.guidance, Procedure)
    assert survivor.guidance.steps == ["run migrations", "push release", "verify health"]
    assert survivor.guidance.params == {"env": "target environment"}
    assert lib.store.keys(p1.id) == [] and lib.store.keys(p2.id) == []
    assert f"review:depends_on_retired:{p1.id}" in lib.get(dep.id).flags

    # Document units merged via LLM keep imported provenance and alpha=1.0 (not observed).
    read_a = lib.add_trajectory(
        Trajectory(
            task="Read Paper A",
            steps=[Step(action="read", observation="passage A")],
            outcome="unknown",
            tags=["reading", "doc"],
        )
    )
    read_b = lib.add_trajectory(
        Trajectory(
            task="Read Paper B",
            steps=[Step(action="read", observation="passage B")],
            outcome="unknown",
            tags=["reading", "doc"],
        )
    )
    d1 = lib.store.put_unit(
        ExperienceUnit(
            goal="Calibrate retrieval thresholds",
            guidance=Lesson(text="Use development-set calibration.", analysis="Paper A result."),
            conditions=Conditions(when="When tuning retrieval thresholds"),
            evidence=[EvidenceRef(trajectory_id=read_a.id, step_span=(0, 0), derived=True)],
            reliability=Reliability(alpha=1.0, beta=1.0, notes=NOT_OBSERVED),
            origin="imported",
            source="doc:Paper A",
            domain="IR / Retrieval",
            source_time="2026-01",
            tags=["document"],
            status="admitted",
        ),
        operation="insert",
    )
    d2 = lib.store.put_unit(
        ExperienceUnit(
            goal="Calibrate retrieval thresholds",
            guidance=Lesson(text="Calibrate cutoffs on held-out queries.", analysis="Paper B result."),
            conditions=Conditions(when="When tuning retrieval thresholds"),
            evidence=[EvidenceRef(trajectory_id=read_b.id, step_span=(0, 0), derived=True)],
            reliability=Reliability(alpha=1.0, beta=1.0, notes=NOT_OBSERVED),
            origin="imported",
            source="doc:Paper B",
            domain="IR / Retrieval",
            source_time="2026-01",
            tags=["document"],
            status="admitted",
        ),
        operation="insert",
    )
    merged_doc = client.post(
        "/api/maintenance/merge/apply",
        json={
            "unit_ids": [d1.id, d2.id],
            "mode": "llm",
            "title": "Calibrate retrieval cutoffs",
            "text": "Calibrate retrieval cutoffs on a held-out development set.",
            "analysis": "Reported across two studies.",
            "when": "When tuning retrieval thresholds",
        },
    )
    assert merged_doc.status_code == 200
    doc_survivor = lib.get(merged_doc.json()["survivor"]["id"])
    assert doc_survivor.origin == "imported"
    assert doc_survivor.source == "doc:multiple documents"
    assert doc_survivor.reliability.alpha == 1.0
    assert "not yet observed" in doc_survivor.reliability.notes
    assert doc_survivor.domain == "IR / Retrieval"
    assert doc_survivor.source_time == "2026-01"
    assert "not yet observed in execution" in (evidence_basis(doc_survivor) or "")
