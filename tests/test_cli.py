import json

from typer.testing import CliRunner

from agentexp.cli import app

runner = CliRunner()


def invoke(*args: str):
    result = runner.invoke(app, list(args))
    assert result.exit_code == 0, result.output
    return result.output


def test_ingest_maintain_search_show(tmp_path, repair_trajectory):
    db = str(tmp_path / "exp.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    out = invoke("ingest", str(path), "--db", db)
    assert "candidates" in out
    out = invoke("maintain", "--db", db, "--dry-run")
    assert "admit" in out and "dry run" in out
    invoke("maintain", "--db", db)
    out = invoke("search", "ModuleNotFoundError: No module named 'yaml'", "--db", db)
    assert "exp_" in out
    unit_id = next(w for w in out.split() if w.startswith("exp_"))
    shown = json.loads(invoke("show", unit_id, "--db", db))
    assert shown["unit"]["status"] == "admitted"
    stats = json.loads(invoke("stats", "--db", db))
    assert stats["trajectories"] == 1
    assert stats["costs"]["formation"]["seconds"] > 0


def test_reindex_embeds_each_admitted_unit_once(tmp_path, repair_trajectory, monkeypatch):
    from helpers import FakeEmbedder

    from agentexp import cli

    db = str(tmp_path / "exp.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    invoke("ingest", str(path), "--db", db)
    invoke("maintain", "--db", db)
    calls = []

    class Counting(FakeEmbedder):
        def embed(self, texts):
            calls.append(len(texts))
            return super().embed(texts)

    monkeypatch.setattr(cli, "_embedder", lambda spec: Counting(name=spec))
    out = invoke("reindex", "--db", db, "--embedder", "counting")
    admitted = int(out.split()[1])
    assert admitted > 0 and len(calls) == admitted  # one embedding call per unit, not two
    calls.clear()
    out = invoke("reindex", "--db", db, "--embedder", "counting")  # same embedder: one pass
    assert int(out.split()[1]) == admitted and len(calls) == admitted


def test_assess_reads_queries_as_lines_or_jsonl(tmp_path, repair_trajectory):
    db = str(tmp_path / "exp.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    invoke("ingest", str(path), "--db", db)
    invoke("maintain", "--db", db)
    assert "unreachable" not in invoke("assess", "--db", db)
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        'Deploy the flask app to staging\n{"prompt": "Rotate the TLS certificates"}\n',
        encoding="utf-8",
    )
    out = invoke("assess", "--db", db, "--queries", str(queries))
    assert "unreachable" in out and "over 2 queries" in out


def test_ingest_openai_messages(tmp_path):
    db = str(tmp_path / "exp.db")
    messages = [
        {"role": "user", "content": "Run the tests"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "c", "function": {"name": "shell", "arguments": '{"cmd": "pytest"}'}}
            ],
        },
        {"role": "tool", "tool_call_id": "c", "content": "3 passed"},
        {"role": "assistant", "content": "All tests pass."},
    ]
    path = tmp_path / "chat.json"
    path.write_text(json.dumps(messages), encoding="utf-8")
    out = invoke("ingest", str(path), "--db", db, "--format", "openai", "--outcome", "success")
    assert "trajectory" in out


def test_import_skills_and_list(tmp_path):
    db = str(tmp_path / "exp.db")
    skill = tmp_path / "skills" / "lint"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: lint\ndescription: Before commits.\n---\n1. ruff\n", encoding="utf-8"
    )
    assert "1" in invoke("import-skills", str(tmp_path / "skills"), "--db", db)
    invoke("maintain", "--db", db)
    assert "lint" in invoke("list", "--db", db, "--status", "admitted")


def test_export_and_import_pack(tmp_path, repair_trajectory):
    db = str(tmp_path / "a.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    invoke("ingest", str(path), "--db", db)
    invoke("maintain", "--db", db)
    pack = str(tmp_path / "pack.jsonl")
    assert "unit" in invoke("export", pack, "--db", db)
    out = invoke("import-pack", pack, "--db", str(tmp_path / "b.db"))
    assert '"trajectory": 1' in out


def test_maintain_trust_packs_admits_deferred_pack_units(tmp_path, repair_trajectory):
    db = str(tmp_path / "a.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    invoke("ingest", str(path), "--db", db)
    invoke("maintain", "--db", db)
    pack = str(tmp_path / "pack.jsonl")
    invoke("export", pack, "--db", db)
    other = str(tmp_path / "b.db")
    invoke("import-pack", pack, "--db", other)
    assert "admit" not in json.loads(invoke("maintain", "--db", other).splitlines()[-1])
    out = invoke("maintain", "--db", other, "--trust-packs")
    assert json.loads(out.splitlines()[-1]).get("admit")
    assert "exp_" in invoke("list", "--db", other, "--status", "admitted")


def test_ui_defaults_to_glm_and_needs_its_key(tmp_path, monkeypatch):
    for name in ("ZHIPUAI_API_KEY", "GLM_API_KEY", "ZAI_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    config = str(tmp_path / "settings.yaml")
    result = runner.invoke(app, ["ui", "--db", str(tmp_path / "x.db"), "--config", config])
    assert result.exit_code != 0 and "ZHIPUAI_API_KEY" in result.output


def test_ui_starts_from_saved_settings_and_options_override_them(tmp_path, monkeypatch):
    import uvicorn

    from agentexp.llm.base import ScriptedLLM
    from agentexp.web.settings import UISettings, load_settings, save_settings

    config = tmp_path / "settings.yaml"
    saved_db = str(tmp_path / "saved.db")
    save_settings(
        UISettings(
            db=saved_db, llm_provider="deepseek", llm_model="m1", llm_base_url="",
            llm_max_concurrency=1, selection_max_candidates=25, selection_max_units=8,
            selection_max_chars=9800,
        ), config
    )
    served = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: served.append(app))
    monkeypatch.setattr(
        "agentexp.web.settings.build_llm", lambda s: served.append(s) or ScriptedLLM(lambda p: "")
    )
    result = runner.invoke(app, ["ui", "--config", str(config)])
    assert result.exit_code == 0, result.output
    assert served[0].llm_spec == "deepseek:m1" and served[0].db == saved_db
    assert served[0].llm_max_concurrency == load_settings(config).llm_max_concurrency == 1
    for settings in (served[0], load_settings(config)):
        assert settings.selection_max_candidates == 25
        assert settings.selection_max_units == 8
        assert settings.selection_max_chars == 9800
    before = config.read_bytes()
    bad = runner.invoke(app, ["ui", "--config", str(config), "--adapter", "strategy_synthesis"])
    assert bad.exit_code == 2 and "unknown adapter" in bad.output
    assert config.read_bytes() == before and len(served) == 2
    other = str(tmp_path / "other.db")
    result = runner.invoke(app, ["ui", "--config", str(config), "--db", other, "--llm", "glm"])
    assert result.exit_code == 0, result.output
    assert served[2].llm_spec == "glm" and served[2].db == other
    assert served[2].recent[:2] == [other, saved_db]


def test_read_learns_from_a_document(tmp_path, monkeypatch):
    from agentexp import cli
    from agentexp.llm.base import ScriptedLLM

    assert runner.invoke(app, ["read", "x.md", "--db", str(tmp_path / "x.db")]).exit_code != 0
    lesson = {
        "goal": "Diagnose missing test dependencies",
        "text": "Read the declared dependencies before editing code.",
        "analysis": "A ModuleNotFoundError usually means a declared package is not installed.",
        "decision_guide": "Editing code cannot fix a missing package, so check declared dependencies first.",
        "when": "Tests fail with ModuleNotFoundError",
        "scope": "Python projects",
        "evidence_spans": [[0, 0]],
        "quote": "read the declared dependencies",
    }
    review = {
        "scores": [
            {"criterion": c, "score": 3}
            for c in [
                "evidential_support",
                "actionability",
                "applicability",
                "reasoning",
                "generality",
            ]
        ],
        "feedback": "Say when not to follow it.",
    }

    def respond(prompt):
        return json.dumps(review if prompt.startswith("You review") else {"lessons": [lesson]})

    monkeypatch.setattr(cli, "_llm", lambda spec: ScriptedLLM(respond))
    doc = tmp_path / "notes.md"
    doc.write_text("# Notes\n\nFirst read the declared dependencies.\n", encoding="utf-8")
    out = invoke("read", str(doc), "--db", str(tmp_path / "x.db"), "--llm", "scripted")
    assert "'Notes' (1 passages): 1 candidates" in out
    assert "review 3.0/5" in out and "feedback: Say when not to follow it." in out
    db = str(tmp_path / "x.db")
    out = invoke("assess", "--db", db, "--llm", "scripted", "--review", "missing")
    assert "reviewed 0, skipped 1 with a current review" in out
    out = invoke("assess", "--db", db, "--llm", "scripted", "--review", "all")
    assert "reviewed 1" in out and "review 3.0/5" in out
    assert "evidential_support  (e)  3.00" in out
    assert " 3.0  " in invoke("list", "--db", str(tmp_path / "x.db"))
    missing = runner.invoke(
        app, ["read", str(tmp_path / "none.md"), "--db", str(tmp_path / "x.db"), "--llm", "s"]
    )
    assert missing.exit_code != 0


def test_projects_scope_imported_skills(tmp_path):
    from agentexp import ExperienceLibrary

    db = str(tmp_path / "exp.db")
    assert "created" in invoke("projects", "--db", db, "--add", "inventory")
    assert "inventory" in invoke("projects", "--db", db)
    skill = tmp_path / "skills" / "lint"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: lint\ndescription: Before commits.\n---\n1. ruff\n", encoding="utf-8"
    )
    invoke("import-skills", str(tmp_path / "skills"), "--db", db, "--project", "inventory")
    with ExperienceLibrary.open(db) as lib:
        project = lib.project("inventory")
        assert {u.project for u in lib.units()} == {project.id}
    missing = runner.invoke(
        app, ["import-skills", str(tmp_path / "skills"), "--db", db, "--project", "nope"]
    )
    assert missing.exit_code != 0


def test_cli_loads_dotenv_without_overriding_env(tmp_path, monkeypatch):
    import os

    db = tmp_path / "from_env.db"
    (tmp_path / ".env").write_text(
        f"AGENTEXP_DB='{db}'\n"
        'export TEST_CLI_KEY="from-dotenv"  # inline comment\n'
        "TEST_CLI_KEEP=from-dotenv\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTEXP_NO_DOTENV", raising=False)
    monkeypatch.delenv("AGENTEXP_DB", raising=False)
    monkeypatch.delenv("TEST_CLI_KEY", raising=False)
    monkeypatch.setenv("TEST_CLI_KEEP", "from-shell")

    try:
        out = invoke("init")
        assert db.exists()
        assert str(db.resolve()) in out
        assert os.environ.get("TEST_CLI_KEY") == "from-dotenv"
        assert os.environ.get("TEST_CLI_KEEP") == "from-shell"
    finally:
        os.environ.pop("AGENTEXP_DB", None)
        os.environ.pop("TEST_CLI_KEY", None)


def test_read_directory_batch_cli(tmp_path, monkeypatch):
    from agentexp import cli
    from agentexp.llm.base import ScriptedLLM

    lesson = {
        "goal": "Diagnose missing test dependencies",
        "text": "Check declared dependencies before editing code.",
        "analysis": "A ModuleNotFoundError usually means a declared package is not installed.",
        "decision_guide": "Editing code cannot fix a missing package, so inspect declared dependencies first.",
        "when": "A test fails with ModuleNotFoundError",
        "conditions": [{"kind": "task", "statement": "Python tests"}],
        "scope": "Python projects",
        "evidence_spans": [[0, 0]],
        "quote": "First read the declared dependencies.",
    }
    review = {
        "scores": [
            {"criterion": c, "score": 4}
            for c in [
                "evidential_support",
                "actionability",
                "applicability",
                "reasoning",
                "generality",
            ]
        ],
        "feedback": "Clear and grounded.",
    }

    def respond(prompt):
        return json.dumps(review if prompt.startswith("You review") else {"lessons": [lesson]})

    monkeypatch.setattr(cli, "_llm", lambda spec: ScriptedLLM(respond))
    docs = tmp_path / "materials"
    docs.mkdir()
    (docs / "a.md").write_text("# A\n\nFirst read the declared dependencies.\n", encoding="utf-8")
    (docs / "b.txt").write_text("First read the declared dependencies.", encoding="utf-8")

    db = str(tmp_path / "batch.db")
    out = invoke("read", str(docs), "--db", db, "--llm", "scripted", "--concurrency", "2")
    assert "concurrency=2" in out
    assert "2/2 files succeeded" in out
    assert "maintenance:" in out


def test_backfill_goal_prepends_goal_key_and_preserves_section_task_keys_and_reviews(
    tmp_path, monkeypatch
):
    from helpers import FakeEmbedder

    from agentexp import ExperienceLibrary, cli
    from agentexp.llm.base import ScriptedLLM
    from agentexp.model import Conditions, CriterionScore, ExperienceUnit, Lesson, Review
    from agentexp.store.base import IndexKey

    db = str(tmp_path / "legacy.db")
    embedder = FakeEmbedder()
    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        unit = ExperienceUnit(
            title="按条件而非来源任务建索引",
            guidance=Lesson(text="使用适用条件和错误症状作为检索键。"),
            conditions=Conditions(when="设计经验库索引结构时"),
            status="admitted",
            origin="imported",
            source="doc:Survey",
        )
        lib.store.put_unit(unit)
        vec = embedder.embed(["4 Organization"])[0]
        lib.store.put_keys(unit.id, [IndexKey(kind="task", text="4 Organization", vector=vec)])
        lib.store.set_meta("embedder", embedder.name)
        lib.store.put_review(
            Review(
                unit_id=unit.id,
                unit_version=unit.version,
                content_hash=unit.content_hash(),
                score=4.0,
                criteria=[
                    CriterionScore(criterion=c, score=4)
                    for c in (
                        "evidential_support",
                        "actionability",
                        "applicability",
                        "reasoning",
                        "generality",
                    )
                ],
                feedback="Good.",
            )
        )

    reply = json.dumps({"items": [{"ref": "U1", "goal": "构建高泛化性的经验库检索索引"}]})
    monkeypatch.setattr(cli, "_llm", lambda spec: ScriptedLLM([reply]))
    monkeypatch.setattr(cli, "_resolved", lambda _db, _spec: embedder)

    out = invoke("backfill-goal", "--db", db, "--llm", "scripted", "--embedder", "fake")
    assert "backfilled goal on 1 units (0 pending)" in out

    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        updated = lib.get(unit.id)
        assert updated.goal == "构建高泛化性的经验库检索索引"
        keys = lib.store.keys(unit.id)
        assert [(k.kind, k.text) for k in keys] == [
            ("goal", "构建高泛化性的经验库检索索引"),
            ("task", "4 Organization"),
        ]
        assert all(k.vector is not None for k in keys)
        assert lib.review_of(unit.id) is not None
        assert lib.review_of(unit.id).score == 4.0


def test_backfill_goal_overwrite_replaces_goal_key_and_feeds_analysis(tmp_path, monkeypatch):
    from helpers import FakeEmbedder

    from agentexp import ExperienceLibrary, cli
    from agentexp.llm.base import ScriptedLLM
    from agentexp.model import Conditions, ExperienceUnit, Lesson
    from agentexp.store.base import IndexKey

    db = str(tmp_path / "overwrite.db")
    embedder = FakeEmbedder()
    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        unit = ExperienceUnit(
            title="RoPE 计算必须强制 float32 以避免长上下文精度丢失",
            goal="强制 RoPE 计算使用 float32 避免长上下文精度丢失",
            guidance=Lesson(
                text="将 RoPE 位置编码计算强制保持在 float32。",
                analysis="bfloat16 尾数位不足会导致长上下文位置索引精度丢失。",
            ),
            conditions=Conditions(when="长上下文推理出现位置相关召回退化时"),
            status="admitted",
            origin="imported",
            source="doc:ACL2025",
        )
        lib.store.put_unit(unit)
        lib.store.put_keys(
            unit.id,
            [
                IndexKey(kind="goal", text=unit.goal, vector=embedder.embed([unit.goal])[0]),
                IndexKey(kind="task", text="RoPE", vector=embedder.embed(["RoPE"])[0]),
            ],
        )
        lib.store.set_meta("embedder", embedder.name)

    scripted = ScriptedLLM(
        [json.dumps({"items": [{"ref": "U1", "goal": "保障长上下文 RoPE 位置编码数值精度"}]})]
    )
    monkeypatch.setattr(cli, "_llm", lambda spec: scripted)
    monkeypatch.setattr(cli, "_resolved", lambda _db, _spec: embedder)

    out = invoke(
        "backfill-goal", "--db", db, "--llm", "scripted", "--embedder", "fake", "--overwrite"
    )
    assert "backfilled goal on 1 units (0 pending)" in out
    # Prompt should feed analysis and avoid anchoring on the prescriptive title.
    prompt_text = scripted.calls[0].prompt
    assert "Problem/analysis:" in prompt_text
    assert "Title:" not in prompt_text

    with ExperienceLibrary.open(db, embedder=embedder) as lib:
        updated = lib.get(unit.id)
        assert updated.goal == "保障长上下文 RoPE 位置编码数值精度"
        goal_keys = [k for k in lib.store.keys(unit.id) if k.kind == "goal"]
        assert len(goal_keys) == 1
        assert goal_keys[0].text == "保障长上下文 RoPE 位置编码数值精度"
        assert goal_keys[0].vector is not None
