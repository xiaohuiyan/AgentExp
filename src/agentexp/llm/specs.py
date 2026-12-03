"""Build models and embedders from ``provider[:model][@base_url]`` specs, as the command line
and the web UI's settings take them. Unknown providers raise ``ValueError``."""

from __future__ import annotations

from agentexp.llm.base import LEXICAL, LLM, Embedder


def llm_from_spec(spec: str | None) -> LLM | None:
    """``provider[:model][@base_url]``: glm, deepseek, anthropic, or openai."""
    if not spec:
        return None
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider in ("glm", "glm-coding", "default"):
        from agentexp.llm.glm import DEFAULT_GLM_MODEL, GLMCodingPlanLLM

        return GLMCodingPlanLLM(model or DEFAULT_GLM_MODEL, base_url=base_url or None)
    if provider == "deepseek":
        from agentexp.llm.deepseek import DEFAULT_DEEPSEEK_MODEL, DeepSeekLLM

        return DeepSeekLLM(model or DEFAULT_DEEPSEEK_MODEL, base_url=base_url or None)
    if provider == "anthropic":
        from agentexp.llm.anthropic import AnthropicLLM

        return AnthropicLLM(model) if model else AnthropicLLM()
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatLLM

        return OpenAICompatLLM(model, base_url=base_url or None)
    raise ValueError(f"unknown LLM provider {provider!r}")


def embedder_from_spec(spec: str) -> Embedder | None:
    """``provider[:model][@base_url]``: bm25 (no embedder), aliyun, zhipu, openai, or st."""
    provider, _, rest = spec.partition(":")
    model, _, base_url = rest.partition("@")
    if provider in (LEXICAL, "none", ""):
        return None
    if provider in ("aliyun", "dashscope"):
        from agentexp.llm.aliyun import DEFAULT_ALIYUN_EMBEDDING_MODEL, AliyunEmbedder

        return AliyunEmbedder(model or DEFAULT_ALIYUN_EMBEDDING_MODEL, base_url=base_url or None)
    if provider in ("zhipu", "zhipuai", "glm"):
        from agentexp.llm.glm import DEFAULT_ZHIPU_EMBEDDING_MODEL, ZhipuEmbedder

        return ZhipuEmbedder(model or DEFAULT_ZHIPU_EMBEDDING_MODEL, base_url=base_url or None)
    if provider == "openai":
        from agentexp.llm.openai_compat import OpenAICompatEmbedder

        return OpenAICompatEmbedder(model or "text-embedding-3-small", base_url=base_url or None)
    if provider == "st":
        from agentexp.llm.openai_compat import SentenceTransformerEmbedder

        return SentenceTransformerEmbedder(model) if model else SentenceTransformerEmbedder()
    raise ValueError(f"unknown embedder {provider!r}")
