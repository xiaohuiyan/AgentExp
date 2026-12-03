"""The web UI's settings file: settings.yaml read at start-up and rewritten on save."""

import json

import yaml

from agentexp.web import settings as settings_module
from agentexp.web.settings import UISettings, load_settings, save_settings


def test_settings_round_trip_through_yaml_without_secrets(tmp_path):
    file = tmp_path / "settings.yaml"
    saved = UISettings(
        db=str(tmp_path / "lib.db"),
        llm_provider="anthropic",
        llm_model="claude-x",
        embedder_provider="st",
        embedder_model="m",
        judge_support=True,
        search_provider="tavily",
        search_max_results=7,
        recent=["a.db", "b.db"],
    )
    save_settings(saved, file)
    text = file.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    assert doc["llm"] == {"provider": "anthropic", "model": "claude-x", "base_url": ""}
    assert doc["embedder"]["provider"] == "st" and doc["judge_support"] is True
    assert doc["search"] == {"provider": "tavily", "max_results": 7}
    assert "sk-" not in text and "api_key:" not in text.lower()
    assert load_settings(file) == saved


def test_yaml_fields_left_out_keep_their_defaults(tmp_path):
    file = tmp_path / "settings.yaml"
    file.write_text("llm:\n  provider: glm\n", encoding="utf-8")
    loaded = load_settings(file)
    assert loaded.llm_spec == "glm:GLM-5.4@https://open.bigmodel.cn/api/coding/paas/v4"
    assert loaded.db == "agentexp.db" and loaded.embedder_provider == "bm25"
    assert loaded.search_provider == "" and loaded.search_max_results == 5


def test_model_and_base_url_default_per_provider():
    assert UISettings().llm_model == "GLM-5.4"
    assert UISettings().llm_base_url == "https://open.bigmodel.cn/api/coding/paas/v4"
    deepseek = UISettings(llm_provider="deepseek", llm_model="m1")
    assert deepseek.llm_base_url == "https://api.deepseek.com"
    assert UISettings(llm_provider="openai").llm_spec == "openai"
    assert UISettings(llm_model="", llm_base_url="").llm_spec == "glm"  # explicit empty kept


def test_a_broken_settings_file_is_ignored(tmp_path):
    file = tmp_path / "settings.yaml"
    file.write_text("llm: [unclosed", encoding="utf-8")
    assert load_settings(file) is None
    file.write_text("- just\n- a list\n", encoding="utf-8")
    assert load_settings(file) is None
    assert load_settings(tmp_path / "missing.yaml") is None


def test_default_location_is_settings_yaml_in_the_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTEXP_SETTINGS", raising=False)
    monkeypatch.delenv("AGENTEXP_UI_CONFIG", raising=False)
    monkeypatch.setattr(settings_module, "LEGACY_CONFIG", tmp_path / "none" / "ui.json")
    written = save_settings(UISettings(db="x.db"))
    assert written == tmp_path / "settings.yaml"
    assert load_settings().db == "x.db"


def test_environment_variable_picks_the_file(tmp_path, monkeypatch):
    file = tmp_path / "elsewhere.yaml"
    monkeypatch.setenv("AGENTEXP_SETTINGS", str(file))
    save_settings(UISettings(db="y.db"))
    assert file.exists() and load_settings().db == "y.db"


def test_an_old_ui_json_is_read_once_when_there_is_no_settings_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTEXP_SETTINGS", raising=False)
    monkeypatch.delenv("AGENTEXP_UI_CONFIG", raising=False)
    legacy = tmp_path / "ui.json"
    legacy.write_text(json.dumps({"db": "old.db", "llm_provider": "openai"}), encoding="utf-8")
    monkeypatch.setattr(settings_module, "LEGACY_CONFIG", legacy)
    assert load_settings().llm_provider == "openai"
    save_settings(load_settings())
    assert (tmp_path / "settings.yaml").exists()
    assert load_settings().db == "old.db"
