from types import SimpleNamespace

import numpy as np
import pytest
from pydantic import BaseModel

from agentexp.llm import HashEmbedder, LLMError, ScriptedLLM, complete_json
from agentexp.llm.anthropic import AnthropicLLM
from agentexp.llm.openai_compat import OpenAICompatEmbedder, OpenAICompatLLM


class Answer(BaseModel):
    value: int


def cosine(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def test_hash_embedder_is_deterministic_and_normalized():
    e = HashEmbedder(dim=64)
    v1, v2 = e.embed(["import error in tests", "import error in tests"])
    assert v1 == v2
    assert len(v1) == 64
    assert np.linalg.norm(v1) == pytest.approx(1.0)


def test_hash_embedder_places_overlapping_texts_closer():
    e = HashEmbedder()
    a, b, c = e.embed(
        [
            "ModuleNotFoundError no module named requests",
            "ModuleNotFoundError no module named numpy",
            "pin the flask version in production",
        ]
    )
    assert cosine(a, b) > cosine(a, c)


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
