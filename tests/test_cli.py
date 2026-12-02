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


def test_audit_reads_queries_as_lines_or_jsonl(tmp_path, repair_trajectory):
    db = str(tmp_path / "exp.db")
    path = tmp_path / "traj.json"
    path.write_text(repair_trajectory.model_dump_json(), encoding="utf-8")
    invoke("ingest", str(path), "--db", db)
    invoke("maintain", "--db", db)
    assert "unreachable" not in invoke("audit", "--db", db)
    queries = tmp_path / "queries.jsonl"
    queries.write_text(
        'Deploy the flask app to staging\n{"prompt": "Rotate the TLS certificates"}\n',
        encoding="utf-8",
    )
    out = invoke("audit", "--db", db, "--queries", str(queries))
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


def test_ui_needs_a_model(tmp_path):
    result = runner.invoke(app, ["ui", "--db", str(tmp_path / "x.db")])
    assert result.exit_code != 0 and "--llm" in result.output
