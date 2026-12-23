"""The web UI's settings file: settings.yaml read at start-up and rewritten on save."""

import json
import os

import pytest
import yaml

from agentexp import settings as settings_module
from agentexp.settings import (
    Settings,
    SettingsError,
    load_keys,
    load_settings,
    save_keys,
    save_settings,
)


def test_only_persisted_settings_migrate_the_retired_adapter(tmp_path):
    path = tmp_path / "settings.yaml"
    path.write_text("adapter: ' Strategy_Synthesis '", encoding="utf-8")
    assert load_settings(path).adapter == "direct"
    with pytest.raises(ValueError, match="unknown adapter"):
        Settings(adapter="strategy_synthesis")


def test_settings_round_trip_through_yaml_without_secrets(tmp_path):
    file = tmp_path / "settings.yaml"
    saved = Settings(
        db=str(tmp_path / "lib.db"),
        llm_provider="anthropic",
        llm_model="claude-x",
        llm_max_concurrency=6,
        embedder_provider="st",
        embedder_model="m",
        judge_support=True,
        selection_max_candidates=32,
        selection_max_units=9,
        selection_max_chars=12500,
        adapter="contextual_grounding",
        search_provider="tavily",
        search_max_results=7,
        reading_max_units=20,
        reading_max_windows=60,
        recent=["a.db", "b.db"],
    )
    save_settings(saved, file)
    text = file.read_text(encoding="utf-8")
    doc = yaml.safe_load(text)
    assert doc["llm"] == {
        "provider": "anthropic",
        "model": "claude-x",
        "base_url": "",
        "max_concurrency": 6,
    }
    assert doc["embedder"]["provider"] == "st" and doc["judge_support"] is True
    assert doc["adapter"] == "contextual_grounding"
    assert doc["selection"] == {"max_candidates": 32, "max_units": 9, "max_chars": 12500}
    assert doc["search"] == {"provider": "tavily", "max_results": 7}
    assert doc["reading"] == {"max_units": 20, "max_windows": 60}
    assert "sk-" not in text and "api_key:" not in text.lower()
    assert load_settings(file) == saved


def test_yaml_fields_left_out_keep_their_defaults(tmp_path):
    file = tmp_path / "settings.yaml"
    file.write_text("llm:\n  provider: glm\n", encoding="utf-8")
    loaded = load_settings(file)
    assert loaded.llm_spec == "glm:GLM-5.4@https://open.bigmodel.cn/api/coding/paas/v4"
    assert loaded.llm_max_concurrency == 4
    assert loaded.library_dir == "library"
    assert loaded.db == "library/agentexp.db" and loaded.embedder_provider == "auto"
    assert loaded.adapter == "direct"
    assert loaded.selection_max_candidates == 10
    assert loaded.selection_max_units == 4
    assert loaded.selection_max_chars == 8000
    assert loaded.search_provider == "tavily" and loaded.search_max_results == 5
    assert (loaded.reading_max_units, loaded.reading_max_windows) == (12, 20)
    # Legacy empty or 'none' search_provider migrates to tavily.
    file.write_text("search:\n  provider: ''\n", encoding="utf-8")
    assert load_settings(file).search_provider == "tavily"
    file.write_text("search:\n  provider: none\n", encoding="utf-8")
    assert load_settings(file).search_provider == "tavily"


@pytest.mark.parametrize("judge", [True, False])
def test_selection_limits_reach_the_web_library(judge):
    from agentexp.llm.base import ScriptedLLM
    from agentexp.utilization import Selector

    settings = Settings(
        embedder_provider="bm25",
        judge_selection=judge,
        selection_max_candidates=45,
        selection_max_units=7,
        selection_max_chars=1234,
    )
    lib = settings_module.open_library_for_settings(":memory:", settings, ScriptedLLM([]))
    selector = Selector(lib.store, **lib.selector_options)
    assert selector.max_units == 7 and selector.max_chars == 1234 and selector.strict_budget
    if judge:
        assert selector.max_candidates == 45 and selector.judge.limit == 7
        assert not selector.judge.adapt
        assert lib._retriever().pool_size >= 45 and lib._retriever().search_budget >= 45
    else:
        assert selector.max_candidates == 7 and selector.judge is None
    lib.store.close()


def test_implicit_candidate_pool_respects_existing_delivery_limit():
    assert Settings(selection_max_units=12).selection_max_candidates == 12
    with pytest.raises(ValueError, match="selection_max_units"):
        Settings(selection_max_units=12, selection_max_candidates=10)


def test_non_direct_adapter_retains_judge_rewrites():
    from agentexp.llm.base import ScriptedLLM

    settings = Settings(embedder_provider="bm25", adapter="guidance_specialization")
    lib = settings_module.open_library_for_settings(":memory:", settings, ScriptedLLM([]))
    try:
        assert lib.selector_options["judge"].adapt
    finally:
        lib.close()


def test_llm_max_concurrency_is_bounded():
    from pydantic import ValidationError

    assert Settings().llm_max_concurrency == 4
    assert Settings(llm_max_concurrency=1).llm_max_concurrency == 1
    assert Settings(llm_max_concurrency=32).llm_max_concurrency == 32
    with pytest.raises(ValidationError):
        Settings(llm_max_concurrency=0)
    with pytest.raises(ValidationError):
        Settings(llm_max_concurrency=33)


def test_model_and_base_url_default_per_provider():
    assert Settings().llm_model == "GLM-5.4"
    assert Settings().llm_base_url == "https://open.bigmodel.cn/api/coding/paas/v4"
    deepseek = Settings(llm_provider="deepseek", llm_model="m1")
    assert deepseek.llm_base_url == "https://api.deepseek.com"
    assert Settings(llm_provider="openai").llm_spec == "openai"
    assert Settings(llm_model="", llm_base_url="").llm_spec == "glm"  # explicit empty kept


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
    written = save_settings(Settings(db="x.db"))
    assert written == tmp_path / "settings.yaml"
    assert load_settings().db == "x.db"


def test_environment_variable_picks_the_file(tmp_path, monkeypatch):
    file = tmp_path / "elsewhere.yaml"
    monkeypatch.setenv("AGENTEXP_SETTINGS", str(file))
    save_settings(Settings(db="y.db"))
    assert file.exists() and load_settings().db == "y.db"


def test_an_old_ui_json_is_read_once_when_there_is_no_settings_yaml(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("AGENTEXP_SETTINGS", raising=False)
    monkeypatch.delenv("AGENTEXP_UI_CONFIG", raising=False)
    legacy = tmp_path / "ui.json"
    saved = {"db": "old.db", "llm_provider": "openai", "adapter": "strategy_synthesis"}
    legacy.write_text(json.dumps(saved), encoding="utf-8")
    monkeypatch.setattr(settings_module, "LEGACY_CONFIG", legacy)
    assert load_settings().llm_provider == "openai"
    assert load_settings().adapter == "direct"
    save_settings(load_settings())
    assert (tmp_path / "settings.yaml").exists()
    assert load_settings().db == "old.db"


def test_saved_keys_replace_their_lines_and_keep_the_rest(tmp_path):
    env = tmp_path / ".env"
    env.write_bytes(b"# mine\r\nAGENTEXP_DB=x.db\r\nexport TAVILY_API_KEY=old\r\n")
    save_keys({"TAVILY_API_KEY": " tvly-new ", "OPENAI_API_KEY": "a b#c", "DEEPSEEK_API_KEY": ""},
              env)
    assert env.read_bytes() == (
        b"# mine\r\nAGENTEXP_DB=x.db\r\nexport TAVILY_API_KEY=tvly-new\r\n"
        b"OPENAI_API_KEY='a b#c'\r\n"
    )
    assert list(tmp_path.iterdir()) == [env]
    assert save_keys({"TAVILY_API_KEY": ""}, tmp_path / "none") is None
    with pytest.raises(SettingsError):
        save_keys({"TAVILY_API_KEY": "a\nPATH=/evil"}, env)


@pytest.mark.parametrize("value", ["sk-1", "a b #c", "it's \"$x\" \\ here"])
def test_saved_keys_are_read_back(tmp_path, monkeypatch, value):
    monkeypatch.setenv("TAVILY_API_KEY", "")
    save_keys({"TAVILY_API_KEY": value}, tmp_path / ".env")
    assert load_keys(tmp_path / ".env") == ["TAVILY_API_KEY"]
    assert os.environ["TAVILY_API_KEY"] == value


def test_loading_keys_reads_only_keys_and_the_environment_wins(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    monkeypatch.setenv("TAVILY_API_KEY", "")
    monkeypatch.delenv("AGENTEXP_DB", raising=False)
    env = tmp_path / ".env"
    env.write_text("OPENAI_API_KEY=file\nTAVILY_API_KEY=tvly  # note\nAGENTEXP_DB=x.db\n",
                   encoding="utf-8")
    assert load_keys(env) == ["TAVILY_API_KEY"]
    assert os.environ["OPENAI_API_KEY"] == "from-shell" and os.environ["TAVILY_API_KEY"] == "tvly"
    assert "AGENTEXP_DB" not in os.environ
    assert load_keys(tmp_path / "missing") == []


def test_the_ui_defaults_to_auto_and_follows_the_library(tmp_path, monkeypatch):
    from agentexp import ExperienceLibrary
    from agentexp.llm.base import embedder_name
    from agentexp.settings import default_factory

    monkeypatch.setenv("ZHIPUAI_API_KEY", "k")  # the default model's key
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    lexical = str(tmp_path / "lexical.db")
    ExperienceLibrary.open(lexical).close()
    assert Settings().embedder_spec == "auto"
    lib, _ = default_factory(Settings(db=lexical))
    assert embedder_name(lib.embedder) == "bm25"
    lib.close()
    lib, _ = default_factory(Settings(db=str(tmp_path / "new.db")))
    assert embedder_name(lib.embedder).startswith("aliyun:")
    lib.close()
    monkeypatch.delenv("DASHSCOPE_API_KEY")  # the model's GLM key alone picks no embedder
    lib, _ = default_factory(Settings(db=str(tmp_path / "other.db")))
    assert embedder_name(lib.embedder) == "bm25"
    lib.close()
