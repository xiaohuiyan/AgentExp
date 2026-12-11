from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel

from agentexp.cli import _embedder as parse_cli_embedder
from agentexp.cli import _llm as parse_cli_llm
from agentexp.llm import (
    ALIYUN_BASE_URL,
    ALIYUN_INTL_BASE_URL,
    DEEPSEEK_BASE_URL,
    DEFAULT_ALIYUN_EMBEDDING_MODEL,
    DEFAULT_DEEPSEEK_MODEL,
    DEFAULT_EMBEDDER_MODEL,
    DEFAULT_EMBEDDER_PROVIDER,
    DEFAULT_GLM_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_ZHIPU_EMBEDDING_MODEL,
    GLM_CODING_BASE_URL,
    GLM_CODING_INTL_BASE_URL,
    ZHIPU_BASE_URL,
    ZHIPU_INTL_BASE_URL,
    AliyunEmbedder,
    DeepSeekLLM,
    GLMCodingPlanLLM,
    LLMError,
    ScriptedLLM,
    ZhipuEmbedder,
    complete_json,
    create_embedder,
    create_llm,
    default_embedder,
    default_llm,
)
from agentexp.llm.anthropic import AnthropicLLM
from agentexp.llm.base import complete, watch_calls
from agentexp.llm.openai_compat import OpenAICompatEmbedder, OpenAICompatLLM


class Answer(BaseModel):
    value: int


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_bm25_is_the_default_and_needs_no_embedder():
    assert create_embedder("bm25") is None
    assert create_embedder("none") is None
    from agentexp.llm.specs import embedder_from_spec

    assert embedder_from_spec("bm25") is None
    assert embedder_from_spec("") is None
    with pytest.raises(ValueError, match="unknown embedder"):
        create_embedder("hash")


def test_scripted_llm_replays_responses_and_records_prompts():
    llm = ScriptedLLM(["first", "second"])
    assert llm.complete("p1") == "first"
    assert llm.complete("p2", system="s") == "second"
    assert [c.prompt for c in llm.calls] == ["p1", "p2"]
    with pytest.raises(LLMError):
        llm.complete("p3")


def test_scripted_llm_accepts_a_function():
    llm = ScriptedLLM(lambda prompt: prompt.upper())
    assert llm.complete("abc") == "ABC"


def test_complete_json_parses_fenced_output():
    llm = ScriptedLLM(['Here you go:\n```json\n{"value": 3}\n```'])
    assert complete_json(llm, "q", Answer) == Answer(value=3)
    assert "value" in llm.calls[0].prompt  # schema is included in the prompt


def test_complete_json_retries_once_then_gives_up():
    llm = ScriptedLLM(["not json", '{"value": 5}'])
    assert complete_json(llm, "q", Answer) == Answer(value=5)
    assert "not json" in llm.calls[1].prompt or "invalid" in llm.calls[1].prompt.lower()
    assert complete_json(ScriptedLLM(["nope", "still nope"]), "q", Answer) is None


class FakeAnthropicClient:
    def __init__(self, stop_reason="end_turn"):
        self.kwargs = None
        self.stop_reason = stop_reason
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(
            stop_reason=self.stop_reason,
            stop_details=None,
            content=[
                SimpleNamespace(type="thinking", thinking=""),
                SimpleNamespace(type="text", text="hello"),
            ],
        )


def test_provider_errors_surface_as_llm_errors():
    def down(**_):
        raise ConnectionError("connection refused")

    anthropic_client = SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(create=down)),
        messages=SimpleNamespace(create=down),
    )
    openai_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=down)))
    for llm in (AnthropicLLM(client=anthropic_client), OpenAICompatLLM("m", client=openai_client)):
        with pytest.raises(LLMError, match="ConnectionError: connection refused"):
            llm.complete("hi")


def test_a_provider_error_in_formation_is_reported_not_raised(repair_trajectory):
    from agentexp.formation import ReflectiveLessonFormer, form

    def down(**_):
        raise ConnectionError("connection refused")

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=down)))
    former = ReflectiveLessonFormer(OpenAICompatLLM("m", client=client))
    result = form(repair_trajectory, [former])
    assert result.units == [] and "connection refused" in result.errors[0]


def test_anthropic_llm_sends_a_messages_request_with_fallbacks():
    client = FakeAnthropicClient()
    llm = AnthropicLLM(client=client)
    assert llm.complete("hi", system="sys") == "hello"
    kw = client.kwargs
    assert kw["model"] == "claude-opus-5-5"
    assert kw["system"] == "sys"
    assert kw["messages"] == [{"role": "user", "content": "hi"}]
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert "temperature" not in kw and "thinking" not in kw


def test_anthropic_llm_without_fallbacks_uses_plain_endpoint():
    client = FakeAnthropicClient()
    AnthropicLLM(client=client, fallbacks=False, effort="low").complete("hi")
    assert "fallbacks" not in client.kwargs
    assert client.kwargs["output_config"] == {"effort": "low"}


def test_anthropic_llm_raises_on_refusal():
    with pytest.raises(LLMError):
        AnthropicLLM(client=FakeAnthropicClient(stop_reason="refusal")).complete("hi")


def test_openai_compat_llm_and_embedder():
    captured = {}

    def create_chat(**kw):
        captured["chat"] = kw
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    def create_emb(**kw):
        captured["emb"] = kw
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.1, 0.2]) for _ in kw["input"]])

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat)),
        embeddings=SimpleNamespace(create=create_emb),
    )
    llm = OpenAICompatLLM("qwen3-32b", client=client)
    assert llm.complete("hi", system="sys") == "ok"
    assert captured["chat"]["messages"][0] == {"role": "system", "content": "sys"}
    emb = OpenAICompatEmbedder("text-embedding-3-small", client=client)
    assert emb.embed(["a", "b"]) == [[0.1, 0.2], [0.1, 0.2]]


def _fake_openai_client(captured: dict):
    def create_chat(**kw):
        captured["chat"] = kw
        msg = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat))
    )


def test_glm_coding_plan_llm_defaults_and_regions(monkeypatch):
    monkeypatch.delenv("GLM_CODING_BASE_URL", raising=False)
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    monkeypatch.delenv("GLM_API_KEY", raising=False)
    captured = {}
    client = _fake_openai_client(captured)

    llm = GLMCodingPlanLLM(client=client)
    assert llm.model == "GLM-5.4" == DEFAULT_GLM_MODEL
    assert llm.base_url == GLM_CODING_BASE_URL
    assert llm.name == "glm-coding:GLM-5.4"
    assert llm.complete("hello", system="sys") == "ok"
    assert captured["chat"]["model"] == "GLM-5.4"
    assert captured["chat"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hello"},
    ]

    intl = GLMCodingPlanLLM(region="intl", client=client)
    assert intl.base_url == GLM_CODING_INTL_BASE_URL

    monkeypatch.setenv("GLM_CODING_BASE_URL", "https://custom.glm.local/v4")
    custom = GLMCodingPlanLLM(client=client)
    assert custom.base_url == "https://custom.glm.local/v4"


def test_glm_coding_plan_reads_api_key_from_env(monkeypatch):
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    monkeypatch.setenv("GLM_API_KEY", "glm-test-key")
    monkeypatch.delenv("GLM_CODING_BASE_URL", raising=False)
    seen = {}

    def fake_client(client, base_url, api_key):
        seen["base_url"] = base_url
        seen["api_key"] = api_key
        return _fake_openai_client({})

    monkeypatch.setattr("agentexp.llm.openai_compat._client", fake_client)
    llm = GLMCodingPlanLLM()
    assert llm.model == "GLM-5.4"
    assert seen == {"base_url": GLM_CODING_BASE_URL, "api_key": "glm-test-key"}


def test_glm_coding_plan_reasoning_effort(monkeypatch):
    monkeypatch.delenv("GLM_REASONING_EFFORT", raising=False)
    captured = {}
    client = _fake_openai_client(captured)

    llm = GLMCodingPlanLLM(client=client)
    assert llm.reasoning_effort == "low"
    llm.complete("hi")
    assert captured["chat"]["reasoning_effort"] == "low"

    monkeypatch.setenv("GLM_REASONING_EFFORT", "medium")
    env_llm = GLMCodingPlanLLM(client=client)
    env_llm.complete("hi")
    assert captured["chat"]["reasoning_effort"] == "medium"

    plain = OpenAICompatLLM("m", client=client)
    plain.complete("hi")
    assert "reasoning_effort" not in captured["chat"]


def test_deepseek_model_from_env(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-v4.1-flash")
    monkeypatch.setattr(
        "agentexp.llm.openai_compat._client", lambda client, base_url, api_key: object()
    )
    assert DeepSeekLLM().model == "deepseek-v4.1-flash"
    assert parse_cli_llm("deepseek").model == "deepseek-v4.1-flash"
    assert create_llm("deepseek").model == "deepseek-v4.1-flash"
    assert parse_cli_llm("deepseek:deepseek-reasoner").model == "deepseek-reasoner"


def test_deepseek_llm_defaults_and_env(monkeypatch):
    monkeypatch.delenv("DEEPSEEK_BASE_URL", raising=False)
    monkeypatch.delenv("DEEPSEEK_MODEL", raising=False)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-test-key")
    seen = {}
    captured = {}

    def fake_client(client, base_url, api_key):
        seen["base_url"] = base_url
        seen["api_key"] = api_key
        return _fake_openai_client(captured)

    monkeypatch.setattr("agentexp.llm.openai_compat._client", fake_client)
    llm = DeepSeekLLM()
    assert llm.model == DEFAULT_DEEPSEEK_MODEL == "deepseek-chat"
    assert llm.base_url == DEEPSEEK_BASE_URL
    assert llm.name == "deepseek:deepseek-chat"
    assert seen == {"base_url": DEEPSEEK_BASE_URL, "api_key": "ds-test-key"}
    assert llm.complete("hi") == "ok"
    assert captured["chat"]["model"] == "deepseek-chat"


def test_default_llm_and_create_llm():
    client = _fake_openai_client({})
    assert DEFAULT_LLM_PROVIDER == "glm-coding"
    assert DEFAULT_LLM_MODEL == "GLM-5.4"

    d = default_llm(client=client)
    assert isinstance(d, GLMCodingPlanLLM)
    assert d.model == "GLM-5.4"
    assert d.name == "glm-coding:GLM-5.4"

    g = create_llm(client=client)
    assert isinstance(g, GLMCodingPlanLLM)
    assert g.model == "GLM-5.4"

    ds = create_llm("deepseek", model="deepseek-reasoner", client=client)
    assert isinstance(ds, DeepSeekLLM)
    assert ds.model == "deepseek-reasoner"
    assert ds.name == "deepseek:deepseek-reasoner"

    with pytest.raises(ValueError):
        create_llm("unknown-provider")


def test_cli_llm_parses_glm_and_deepseek(monkeypatch):
    seen = []

    def fake_client(client, base_url, api_key):
        seen.append((base_url, api_key))
        return _fake_openai_client({})

    monkeypatch.setattr("agentexp.llm.openai_compat._client", fake_client)

    glm_default = parse_cli_llm("glm")
    assert isinstance(glm_default, GLMCodingPlanLLM)
    assert glm_default.model == "GLM-5.4"
    assert glm_default.base_url == GLM_CODING_BASE_URL

    glm_custom = parse_cli_llm("glm-coding:GLM-5.4@https://api.z.ai/api/coding/paas/v4")
    assert isinstance(glm_custom, GLMCodingPlanLLM)
    assert glm_custom.base_url == GLM_CODING_INTL_BASE_URL

    ds = parse_cli_llm("deepseek:deepseek-reasoner")
    assert isinstance(ds, DeepSeekLLM)
    assert ds.model == "deepseek-reasoner"
    assert ds.base_url == DEEPSEEK_BASE_URL


def _fake_embed_client(captured: dict):
    def create_emb(**kw):
        captured["emb"] = kw
        return SimpleNamespace(data=[SimpleNamespace(embedding=[0.25, 0.75]) for _ in kw["input"]])

    return SimpleNamespace(embeddings=SimpleNamespace(create=create_emb))


def test_aliyun_embedder_defaults_regions_and_env(monkeypatch):
    monkeypatch.delenv("DASHSCOPE_BASE_URL", raising=False)
    monkeypatch.delenv("ALIYUN_BASE_URL", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_KEY", raising=False)
    monkeypatch.setenv("ALIYUN_API_KEY", "aliyun-test-key")
    seen = {}
    captured = {}

    def fake_client(client, base_url, api_key):
        seen["base_url"] = base_url
        seen["api_key"] = api_key
        return _fake_embed_client(captured)

    monkeypatch.setattr("agentexp.llm.openai_compat._client", fake_client)
    emb = AliyunEmbedder(dimensions=512)
    assert emb.model == DEFAULT_ALIYUN_EMBEDDING_MODEL == "qwen3.7-text-embedding"
    assert emb.base_url == ALIYUN_BASE_URL
    assert emb.name == "aliyun:qwen3.7-text-embedding"
    assert seen == {"base_url": ALIYUN_BASE_URL, "api_key": "aliyun-test-key"}
    assert emb.embed(["hello", "world"]) == [[0.25, 0.75], [0.25, 0.75]]
    assert captured["emb"] == {
        "model": "qwen3.7-text-embedding",
        "input": ["hello", "world"],
        "dimensions": 512,
    }

    intl = AliyunEmbedder(region="intl", client=_fake_embed_client({}))
    assert intl.base_url == ALIYUN_INTL_BASE_URL

    monkeypatch.setenv("DASHSCOPE_BASE_URL", "https://custom.dashscope.local/v1")
    custom = AliyunEmbedder(client=_fake_embed_client({}))
    assert custom.base_url == "https://custom.dashscope.local/v1"


def test_zhipu_embedder_defaults_regions_and_env(monkeypatch):
    monkeypatch.delenv("ZHIPU_BASE_URL", raising=False)
    monkeypatch.delenv("ZHIPUAI_BASE_URL", raising=False)
    monkeypatch.delenv("ZHIPUAI_API_KEY", raising=False)
    monkeypatch.setenv("GLM_API_KEY", "zhipu-test-key")
    seen = {}
    captured = {}

    def fake_client(client, base_url, api_key):
        seen["base_url"] = base_url
        seen["api_key"] = api_key
        return _fake_embed_client(captured)

    monkeypatch.setattr("agentexp.llm.openai_compat._client", fake_client)
    emb = ZhipuEmbedder(dimensions=1024)
    assert emb.model == DEFAULT_ZHIPU_EMBEDDING_MODEL == "embedding-3"
    assert emb.base_url == ZHIPU_BASE_URL
    assert emb.name == "zhipu:embedding-3"
    assert seen == {"base_url": ZHIPU_BASE_URL, "api_key": "zhipu-test-key"}
    assert emb.embed(["a"]) == [[0.25, 0.75]]
    assert captured["emb"] == {
        "model": "embedding-3",
        "input": ["a"],
        "dimensions": 1024,
    }

    intl = ZhipuEmbedder(region="intl", client=_fake_embed_client({}))
    assert intl.base_url == ZHIPU_INTL_BASE_URL

    monkeypatch.setenv("ZHIPU_BASE_URL", "https://custom.zhipu.local/v4")
    custom = ZhipuEmbedder(client=_fake_embed_client({}))
    assert custom.base_url == "https://custom.zhipu.local/v4"


def test_create_embedder_and_cli_parse(monkeypatch):
    client = _fake_embed_client({})
    assert DEFAULT_EMBEDDER_PROVIDER == "aliyun"
    assert DEFAULT_EMBEDDER_MODEL == "qwen3.7-text-embedding"

    d = default_embedder(client=client)
    assert isinstance(d, AliyunEmbedder)
    assert d.model == "qwen3.7-text-embedding"

    al = create_embedder(client=client)
    assert isinstance(al, AliyunEmbedder)
    assert al.model == "qwen3.7-text-embedding"

    ds = create_embedder("dashscope", model="text-embedding-v3", client=client)
    assert isinstance(ds, AliyunEmbedder)
    assert ds.model == "text-embedding-v3"

    zp = create_embedder("zhipu", client=client)
    assert isinstance(zp, ZhipuEmbedder)
    assert zp.model == "embedding-3"

    with pytest.raises(ValueError):
        create_embedder("unknown-embedder")

    seen = []
    monkeypatch.setattr(
        "agentexp.llm.openai_compat._client",
        lambda c, base_url, api_key: seen.append((base_url, api_key)) or client,
    )
    cli_al = parse_cli_embedder("aliyun:text-embedding-v3@https://dashscope-intl.aliyuncs.com/compatible-mode/v1")
    assert isinstance(cli_al, AliyunEmbedder)
    assert cli_al.model == "text-embedding-v3"
    assert cli_al.base_url == ALIYUN_INTL_BASE_URL

    cli_zp = parse_cli_embedder("zhipu")
    assert isinstance(cli_zp, ZhipuEmbedder)
    assert cli_zp.model == "embedding-3"
    assert cli_zp.base_url == ZHIPU_BASE_URL


def test_auto_keeps_a_library_on_its_embedder_and_picks_one_for_a_new_library():
    from agentexp.llm.specs import resolve_embedder_spec

    assert resolve_embedder_spec("bm25", "aliyun:m") == "bm25"  # an explicit spec is kept
    assert resolve_embedder_spec("zhipu:x", None, {"DASHSCOPE_API_KEY": "k"}) == "zhipu:x"
    # An indexed library stays on what it was indexed with, whatever keys are set.
    keys = {"DASHSCOPE_API_KEY": "k"}
    assert resolve_embedder_spec("auto", "bm25", keys) == "bm25"
    assert resolve_embedder_spec("auto", "zhipu:embedding-3", keys) == "zhipu:embedding-3"
    assert resolve_embedder_spec("auto", "openai-compat:small", keys) == "openai:small"
    assert resolve_embedder_spec("auto", "sentence-transformers:mini", keys) == "st:mini"
    assert resolve_embedder_spec("auto", "fake", keys) == "bm25"
    # A new library: the first embedder whose key is set, else bm25.
    assert resolve_embedder_spec("AUTO", None, keys) == "aliyun"
    assert resolve_embedder_spec("auto", None, {"ALIYUN_API_KEY": "k"}) == "aliyun"
    assert resolve_embedder_spec("auto", None, {"DASHSCOPE_API_KEY": ""}) == "bm25"
    # Model keys do not count: a GLM Coding Plan key does not cover embeddings.
    models = {"ZHIPUAI_API_KEY": "k", "OPENAI_API_KEY": "k"}
    assert resolve_embedder_spec("auto", None, models) == "bm25"


def test_the_recorded_embedder_is_read_without_touching_the_file(tmp_path):
    import sqlite3

    from agentexp import ExperienceLibrary
    from agentexp.store.sqlite import recorded_embedder

    missing = tmp_path / "new.db"
    assert recorded_embedder(missing) is None and not missing.exists()
    assert recorded_embedder(":memory:") is None
    path = tmp_path / "lib.db"
    ExperienceLibrary.open(str(path)).close()
    assert recorded_embedder(path) == "bm25"
    other = tmp_path / "other.db"
    sqlite3.connect(other).close()
    assert recorded_embedder(other) is None


def test_the_cli_opens_an_existing_lexical_library_as_it_was_indexed(tmp_path, monkeypatch):
    from agentexp import ExperienceLibrary
    from agentexp.cli import _open

    path = str(tmp_path / "lib.db")
    ExperienceLibrary.open(path).close()
    monkeypatch.setenv("DASHSCOPE_API_KEY", "k")
    with _open(path) as lib:  # auto: no mismatch error, no re-embedding
        assert lib.embedder is None
    with _open(str(tmp_path / "new.db")) as lib:
        assert lib.embedder is not None and lib.embedder.name.startswith("aliyun:")


def test_watch_calls_sees_each_call_start_and_end_with_its_reasoning():
    def create_chat(**kw):
        msg = SimpleNamespace(content="42", reasoning_content="six times seven")
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)], usage=None)

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create_chat)))
    llm = OpenAICompatLLM("deepseek-reasoner", client=client)
    seen = []
    with watch_calls(lambda call: seen.append((call.done, call.response, call.reasoning))):
        assert complete(llm, "6*7?") == "42"
    assert seen == [(False, None, None), (True, "42", "six times seven")]
    assert complete(llm, "again") == "42"  # outside the context nothing is watched
    assert len(seen) == 2

    failing = ScriptedLLM([])
    calls = []
    with watch_calls(calls.append), pytest.raises(LLMError):
        complete(failing, "x")
    assert calls[-1].done and "no response left" in calls[-1].error


def test_anthropic_llm_keeps_thinking_apart_from_the_answer():
    blocks = [
        SimpleNamespace(type="thinking", thinking="weigh it"),
        SimpleNamespace(type="text", text="answer"),
    ]
    response = SimpleNamespace(content=blocks, usage=None, stop_reason="end_turn")
    client = SimpleNamespace(messages=SimpleNamespace(create=lambda **kw: response))
    llm = AnthropicLLM(client=client, fallbacks=False)
    assert llm.complete("q") == "answer" and llm.last_reasoning == "weigh it"
