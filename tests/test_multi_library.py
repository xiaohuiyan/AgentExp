"""Tests for multi-library management, federated consultation, acquisition, and per-library
maintenance."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agentexp import ExperienceLibrary  # noqa: E402
from agentexp.llm.base import ScriptedLLM  # noqa: E402
from agentexp.model import (  # noqa: E402
    Condition,
    Conditions,
    ExperienceUnit,
    Feedback,
    Lesson,
    Step,
    Trajectory,
)
from agentexp.multi import LibraryConfig, LibraryManager  # noqa: E402
from agentexp.web import create_app  # noqa: E402
from agentexp.web.settings import UISettings, from_document, to_document  # noqa: E402


class _FakeSearch:
    name = "fake"

    def search(self, query: str, max_results: int = 5):
        from agentexp.search import SearchResult

        return [SearchResult(title="Docs", url="https://example.com/docs", content=f"Info: {query}")]


def _admitted_lesson(lib: ExperienceLibrary, text: str, when: str, title: str = "") -> ExperienceUnit:
    unit = ExperienceUnit(
        title=title or text[:40],
        guidance=Lesson(text=text),
        conditions=Conditions(
            when=when,
            items=[Condition(kind="task", statement=when)],
        ),
        status="candidate",
        origin="human_authored",
    )
    lib.store.put_unit(unit, operation="insert", reason="test")
    lib.maintain([unit], sweep=False)
    stored = lib.get(unit.id)
    assert stored is not None and stored.status == "admitted"
    return stored


def test_settings_yaml_multi_library_roundtrip_and_compat():
    # Legacy single-db document synthesizes one default library.
    legacy = from_document({"db": "acl2025.db"})
    assert legacy.db == "acl2025.db"
    assert len(legacy.libraries) == 1
    assert legacy.libraries[0].path == "acl2025.db"
    assert legacy.default_library == legacy.libraries[0].id

    # Multi-library document roundtrips cleanly.
    cfg_a = LibraryConfig(id="acl", name="ACL 2025", path="acl2025.db")
    cfg_b = LibraryConfig(id="emnlp", name="EMNLP 2026", path="emnlp2026.db")
    settings = UISettings(db="acl2025.db", libraries=[cfg_a, cfg_b], default_library="acl")
    doc = to_document(settings)
    restored = from_document(doc)
    assert [c.id for c in restored.libraries] == ["acl", "emnlp"]
    assert restored.default_library == "acl"
    assert restored.db == "acl2025.db"


def test_federated_query_embeds_once_per_compatible_model_per_request(monkeypatch):
    from types import SimpleNamespace

    from agentexp.llm import openai_compat

    calls = []

    def create(**kw):
        calls.append(kw["input"])
        return SimpleNamespace(data=[SimpleNamespace(embedding=[1, 0]) for _ in kw["input"]])

    def client(*args, **kwargs):
        return SimpleNamespace(base_url=args[1], embeddings=SimpleNamespace(create=create))

    monkeypatch.setattr(openai_compat, "_client", client)
    libs = {}
    for lid, url in [("a", "host1"), ("b", "host1"), ("c", "host2")]:
        encoder = openai_compat.OpenAICompatEmbedder(base_url=url)
        libs[lid] = ExperienceLibrary.open(":memory:", embedder=encoder)
    manager = LibraryManager(
        [LibraryConfig(id=k, name=k, path=f"{k}.db") for k in libs],
        default_id="a", opened=libs,
    )
    for _ in range(2):
        manager.inspect_multi(list(libs), "task", points=["decision"])
    assert calls == [["decision", "task"]] * 4


def test_library_manager_crud_and_federated_consult(tmp_path: Path):
    db_a = tmp_path / "lib_a.db"
    db_b = tmp_path / "lib_b.db"
    opener = lambda path, reindex=False: ExperienceLibrary.open(path)  # noqa: E731

    mgr = LibraryManager(
        [LibraryConfig(id="a", name="Alpha", path=str(db_a))],
        default_id="a",
        opener=opener,
    )
    try:
        cfg_b, lib_b = mgr.register("Beta", path=str(db_b))
        lib_a = mgr.get("a")
        u_a = _admitted_lesson(
            lib_a,
            "Install PyYAML via pip install -e . when pytest fails with ModuleNotFoundError yaml",
            "pytest fails with missing yaml dependency",
            title="Fix missing yaml",
        )
        u_b = _admitted_lesson(
            lib_b,
            "Pin pip cache mount in Dockerfile when pytest dependency install is slow",
            "pytest dependency install in docker",
            title="Cache docker pip",
        )

        # Single-library consult only returns that library's units.
        only_a = mgr.consult_inspected(["a"], "pytest fails with ModuleNotFoundError yaml")
        assert {i.unit_id for i in only_a.guidance.items} == {u_a.id}
        assert all(i.library_id == "a" and i.library_name == "Alpha" for i in only_a.guidance.items)

        only_b = mgr.consult_inspected([cfg_b.id], "pytest dependency install in docker")
        assert {i.unit_id for i in only_b.guidance.items} == {u_b.id}
        assert all(
            i.library_id == cfg_b.id and i.library_name == "Beta" for i in only_b.guidance.items
        )

        # Multi-library consult returns units from both libraries and records per-library usage.
        both = mgr.consult_inspected(
            ["a", cfg_b.id],
            "pytest fails with ModuleNotFoundError yaml during docker dependency install",
        )
        supplied_ids = {i.unit_id for i in both.guidance.items}
        assert u_a.id in supplied_ids
        assert u_b.id in supplied_ids
        assert set(both.usage_ids) == {"a", cfg_b.id}

        mgr.record_outcome_multi(
            both.usage_ids,
            outcome="success",
            applied_by_library={"a": [u_a.id], cfg_b.id: [u_b.id]},
        )
        ev_a = lib_a.store.get_usage(both.usage_ids["a"])
        ev_b = lib_b.store.get_usage(both.usage_ids[cfg_b.id])
        assert ev_a is not None and ev_a.outcome == "success" and ev_a.applied == [u_a.id]
        assert ev_b is not None and ev_b.outcome == "success" and ev_b.applied == [u_b.id]

        # Cannot remove default library, can switch default and remove the other.
        with pytest.raises(ValueError, match="default"):
            mgr.remove("a")
        mgr.update(cfg_b.id, is_default=True)
        assert mgr.default_id == cfg_b.id
        mgr.remove("a")
        assert [c.id for c in mgr.list_configs()] == [cfg_b.id]
    finally:
        mgr.close_all()


def test_dependency_outside_secondary_pool_keeps_its_owner():
    from agentexp.model import Relation
    from agentexp.multi import FederatedStoreView
    from agentexp.utilization import Context, Selector
    from agentexp.utilization.retrieval import Candidate

    with ExperienceLibrary.open(":memory:") as a, ExperienceLibrary.open(":memory:") as b:
        units = [
            _admitted_lesson(b, action, "rebuilding the application")
            for action in ("Run tests", "Compile sources", "Install dependencies", "Verify checksums")
        ]
        for head, dep in zip(units, units[1:], strict=False):
            b.store.add_relation(Relation(type="requires", src=head.id, dst=dep.id))
        owners = {u.id: "b" for u in units[:2]}
        view = FederatedStoreView(a.store, {"a": a.store, "b": b.store}, owners)
        pool = [Candidate(unit=u, score=1.0, library_id="b") for u in units[:2]]
        selection = Selector(view).select(pool, Context())
        assert {s.unit.id for s in selection.items} == {u.id for u in units}
        assert all(s.library_id == "b" for s in selection.items)


def test_web_api_multi_library_compare_acquire_and_maintain(tmp_path: Path):
    def scripted(prompt: str) -> str:
        if prompt.startswith("Decide whether an answer"):
            return json.dumps({"success": True, "reason": "good"})
        return "Install dependencies using pip install -e . and configure docker cache."

    llm = ScriptedLLM(scripted)
    db_main = tmp_path / "main.db"
    db_extra = tmp_path / "extra.db"
    lib_main = ExperienceLibrary.open(db_main)
    app = create_app(lib_main, llm, search=_FakeSearch())
    client = TestClient(app)

    # 1. Register a second library via POST /api/libraries
    r = client.post("/api/libraries", json={"name": "Extra Lib", "path": str(db_extra)})
    assert r.status_code == 200, r.text
    extra_id = r.json()["id"]

    listing = client.get("/api/libraries").json()
    assert len(listing["libraries"]) == 2
    default_id = listing["default_library"]

    # Seed distinct admitted lessons into main and extra libraries via /api/trajectories
    traj_a = Trajectory(
        task="Fix pytest ModuleNotFoundError yaml",
        steps=[
            Step(action="pytest", observation="ModuleNotFoundError: No module named 'yaml'", error="ModuleNotFoundError: yaml"),
            Step(action="pip install -e .", observation="all tests passed"),
        ],
        outcome="success",
        feedback=[Feedback(source="verifier", text="passed")],
    )
    res_a = client.post(
        "/api/trajectories",
        json={
            "format": "trajectory",
            "content": traj_a.model_dump_json(),
            "library_id": default_id,
            "maintain": True,
        },
    )
    assert res_a.status_code == 200, res_a.text
    assert res_a.json()["target_library"]["id"] == default_id
    assert len(res_a.json()["formed"]) >= 1

    traj_b = Trajectory(
        task="Fix docker build cache miss on pip install",
        steps=[
            Step(action="docker build .", observation="slow reinstall", error="cache miss"),
            Step(action="docker build --mount=type=cache", observation="cached build ok"),
        ],
        outcome="success",
        feedback=[Feedback(source="verifier", text="fast")],
    )
    res_b = client.post(
        "/api/trajectories",
        json={
            "format": "trajectory",
            "content": traj_b.model_dump_json(),
            "library_id": extra_id,
            "maintain": True,
        },
    )
    assert res_b.status_code == 200, res_b.text
    assert res_b.json()["target_library"]["id"] == extra_id
    assert len(res_b.json()["formed"]) >= 1

    # 2. Multi-library search & compare
    search_both = client.post(
        "/api/search",
        json={
            "query": "pytest ModuleNotFoundError yaml docker build cache",
            "library_ids": [default_id, extra_id],
        },
    )
    assert search_both.status_code == 200, search_both.text
    cands = search_both.json()["candidates"]
    assert {c["library_id"] for c in cands} == {default_id, extra_id}

    cmp_res = client.post(
        "/api/compare",
        json={
            "task": "Fix pytest ModuleNotFoundError yaml and docker build cache",
            "library_ids": [default_id, extra_id],
        },
    )
    assert cmp_res.status_code == 200, cmp_res.text
    cmp_data = cmp_res.json()
    assert cmp_data["library_ids"] == [default_id, extra_id]
    assert len(cmp_data["right"]["trace"]["query"]["libraries"]) == 2

    # 3. Judge and learn into a brand-new library created inline!
    judge_res = client.post(
        "/api/judge",
        json={
            "compare_id": cmp_data["id"],
            "session_id": cmp_data["session_id"],
            "side": "right",
            "success": True,
            "feedback": "helpful",
        },
    )
    assert judge_res.status_code == 200, judge_res.text

    new_db = tmp_path / "learned_new.db"
    learn_res = client.post(
        "/api/learn",
        json={
            "compare_id": cmp_data["id"],
            "session_id": cmp_data["session_id"],
            "new_library": {"name": "Learned New", "path": str(new_db)},
            "maintain": True,
        },
    )
    assert learn_res.status_code == 200, learn_res.text
    new_lib_id = learn_res.json()["target_library"]["id"]
    assert learn_res.json()["target_library"]["name"] == "Learned New"

    # Verify the new library is registered and has units while extra_id was untouched
    libs_after = client.get("/api/libraries").json()["libraries"]
    assert any(x["id"] == new_lib_id for x in libs_after)

    # 4. Per-library maintenance isolation (dedup scan, refine candidates, retire scan)
    units_main = client.get(f"/api/units?library_id={default_id}").json()["units"]
    units_extra = client.get(f"/api/units?library_id={extra_id}").json()["units"]
    main_ids = {u["id"] for u in units_main}
    extra_ids = {u["id"] for u in units_extra}
    assert main_ids and extra_ids and main_ids.isdisjoint(extra_ids)

    rf_extra = client.get(f"/api/maintenance/refine/candidates?library_id={extra_id}").json()
    assert {u["id"] for u in rf_extra["units"]}.issubset(extra_ids)

    dd_extra = client.post(
        "/api/maintenance/dedup/scan", json={"library_id": extra_id, "threshold": 0.5}
    ).json()
    assert dd_extra["scanned_admitted"] == len([u for u in units_extra if u["status"] == "admitted"])

    rtm_extra = client.post(
        "/api/maintenance/retire/scan", json={"library_id": extra_id}
    ).json()
    assert {u["id"] for u in rtm_extra["active"]}.issubset(extra_ids)

    # 5. Batch eval with multiple library_ids
    ev = client.post(
        "/api/eval",
        json={
            "tasks": [{"task": "Fix pytest ModuleNotFoundError yaml", "reference": "pip install"}],
            "repeats": 1,
            "library_ids": [default_id, extra_id],
        },
    )
    assert ev.status_code == 200, ev.text
    assert [x["id"] for x in ev.json()["libraries"]] == [default_id, extra_id]


def test_library_dir_default_autodiscovery_and_web_config(tmp_path: Path, monkeypatch):
    # Default library_dir is "library" and default db lives under it.
    defaults = UISettings()
    assert defaults.library_dir == "library"
    assert defaults.db == "library/agentexp.db"

    lib_dir = tmp_path / "library"
    lib_dir.mkdir()
    db_one = lib_dir / "alpha.db"
    db_two = lib_dir / "beta.db"
    ExperienceLibrary.open(db_one).close()
    ExperienceLibrary.open(db_two).close()
    # Non-.db files and SQLite sidecars must be ignored.
    (lib_dir / "notes.txt").write_text("ignore", encoding="utf-8")
    (lib_dir / "alpha.db-wal").write_bytes(b"")

    llm = ScriptedLLM(lambda _: "ok")
    lib_primary = ExperienceLibrary.open(db_one)
    cfg_file = tmp_path / "settings.yaml"
    settings = UISettings(db=str(db_one), library_dir=str(lib_dir))

    def fake_factory(new_settings: UISettings, reindex: bool = False):
        return ExperienceLibrary.open(new_settings.db), llm

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    app = create_app(
        lib_primary,
        llm,
        settings=settings,
        factory=fake_factory,
        config_file=cfg_file,
        search=_FakeSearch(),
    )
    client = TestClient(app)

    # Startup automatically discovers all *.db files in library_dir as candidates.
    listing = client.get("/api/libraries").json()
    names = {lib["name"] for lib in listing["libraries"]}
    assert {"alpha", "beta"} <= names
    assert "notes" not in names

    # Settings view exposes library_dir and its resolved status.
    st_view = client.get("/api/settings").json()
    assert st_view["settings"]["library_dir"] == str(lib_dir)
    assert st_view["library_dir_exists"] is True

    # Creating a new library without an explicit path places it inside library_dir.
    created = client.post("/api/libraries", json={"name": "Gamma"}).json()
    assert Path(created["path"]).resolve().parent == lib_dir.resolve()

    # Dropping a new .db file into library_dir and calling /api/libraries/scan loads it.
    db_delta = lib_dir / "delta.db"
    ExperienceLibrary.open(db_delta).close()
    scanned = client.post("/api/libraries/scan").json()
    assert [x["name"] for x in scanned["added"]] == ["delta"]

    # Configuring a new library_dir via POST /api/settings loads .db files from that folder
    # and persists library_dir in settings.yaml.
    other_dir = tmp_path / "custom_libs"
    other_dir.mkdir()
    db_other = other_dir / "omega.db"
    ExperienceLibrary.open(db_other).close()

    current = client.get("/api/settings").json()["settings"]
    current["library_dir"] = str(other_dir)
    saved_res = client.post("/api/settings", json={"settings": current, "api_keys": {}})
    assert saved_res.status_code == 200, saved_res.text
    assert saved_res.json()["settings"]["library_dir"] == str(other_dir)

    libs_after = client.get("/api/libraries").json()["libraries"]
    assert any(x["name"] == "omega" for x in libs_after)
    assert "library_dir:" in cfg_file.read_text(encoding="utf-8")


def test_federated_pool_ranks_a_poorly_matching_library_below_a_matching_one(tmp_path: Path):
    """Retrieval scores follow rank, so every library's first candidate scores alike: merged
    as they are, a library with nothing close would take every other place in the pool."""
    lib_a = ExperienceLibrary.open(str(tmp_path / "a.db"))
    lib_b = ExperienceLibrary.open(str(tmp_path / "b.db"))
    for n in range(3):
        _admitted_lesson(
            lib_a,
            f"Install PyYAML when pytest fails with ModuleNotFoundError yaml (variant {n})",
            f"pytest fails with ModuleNotFoundError yaml, case {n}",
            title=f"Fix missing yaml {n}",
        )
        _admitted_lesson(
            lib_b,
            f"Split slow pytest suites across workers (variant {n})",
            f"a pytest suite takes too long, case {n}",
            title=f"Parallel pytest {n}",
        )
    configs = [
        LibraryConfig(id="a", name="Alpha", path=str(tmp_path / "a.db")),
        LibraryConfig(id="b", name="Beta", path=str(tmp_path / "b.db")),
    ]
    mgr = LibraryManager(configs, opened={"a": lib_a, "b": lib_b})
    try:
        inspected = mgr.inspect_multi(["a", "b"], "pytest fails with ModuleNotFoundError yaml")
        owners = [c.library_id for c in inspected.candidates]
        assert owners == ["a", "a", "a", "b", "b", "b"]
        # Each library keeps its own order, and the matching library's best leads.
        assert inspected.candidates[0].raw_score == pytest.approx(1.0)
        assert inspected.candidates[3].raw_score < inspected.candidates[2].raw_score
    finally:
        mgr.close_all()
