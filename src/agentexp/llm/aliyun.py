"""Aliyun DashScope decision and embedding providers. Embeddings use the compatible API
(``pip install "agentexp[openai]"``).

Defaults to the DashScope China endpoint
(``https://dashscope.aliyuncs.com/compatible-mode/v1``) and model ``qwen3.7-text-embedding``.
Pass ``region="intl"`` for the Singapore international endpoint
(``https://dashscope-intl.aliyuncs.com/compatible-mode/v1``), or pass ``base_url`` / set
``DASHSCOPE_BASE_URL`` (or ``ALIYUN_BASE_URL``). Reads ``DASHSCOPE_API_KEY`` or
``ALIYUN_API_KEY`` from the environment.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Literal

from agentexp.llm.base import LLMError, PerThreadUsage
from agentexp.llm.openai_compat import OpenAICompatEmbedder

ALIYUN_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
ALIYUN_INTL_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
DEFAULT_ALIYUN_EMBEDDING_MODEL = "qwen3.7-text-embedding"


class BailianDecisionModel:
    """Transport for System One. Use the common metering/trace wrapper with JSON bodies."""

    model = "decision-model"
    name = "aliyun:decision-model"
    last_usage = PerThreadUsage()

    def __init__(self, workspace: str, region: str, api_key: str) -> None:
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", workspace):
            raise ValueError("Set DASHSCOPE_WORKSPACE_ID to the Bailian workspace ID")
        if not re.fullmatch(r"[a-z0-9-]+", region):
            raise ValueError("Invalid DASHSCOPE_REGION")
        if not api_key:
            raise ValueError("DASHSCOPE_API_KEY is required for decision-model")
        self._key = api_key
        self._url = (
            f"https://{workspace}.{region}.maas.aliyuncs.com/compatible-mode/v1/systemone"
        )

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        if system is not None or max_tokens is not None:
            raise LLMError("System One only accepts structured decisions")
        self.last_usage = None
        request = urllib.request.Request(
            self._url,
            data=prompt.encode("utf-8"),
            headers={"Authorization": f"Bearer {self._key}", "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.load(response)
        except urllib.error.HTTPError as exc:
            raise LLMError(f"decision-model: HTTP {exc.code}") from exc
        except (OSError, ValueError) as exc:
            raise LLMError(f"decision-model: {type(exc).__name__}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("answers"), dict):
            raise LLMError("decision-model: missing answers")
        usage = data.get("usage")
        if isinstance(usage, dict):
            count = usage.get("input_tokens")
            if type(count) is int and count >= 0:
                self.last_usage = (count, 0)
        return json.dumps(data, ensure_ascii=False)


class AliyunEmbedder(OpenAICompatEmbedder):
    """OpenAI-compatible embedding client targeting Aliyun DashScope."""

    def __init__(
        self,
        model: str = DEFAULT_ALIYUN_EMBEDDING_MODEL,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        region: Literal["cn", "intl"] = "cn",
        dimensions: int | None = None,
        batch_size: int = 10,
        client: Any = None,
    ) -> None:
        resolved_base_url = (
            base_url
            or os.getenv("DASHSCOPE_BASE_URL")
            or os.getenv("ALIYUN_BASE_URL")
            or (ALIYUN_INTL_BASE_URL if region == "intl" else ALIYUN_BASE_URL)
        )
        resolved_api_key = (
            api_key
            or os.getenv("DASHSCOPE_API_KEY")
            or os.getenv("ALIYUN_API_KEY")
        )
        super().__init__(
            model,
            base_url=resolved_base_url,
            api_key=resolved_api_key,
            dimensions=dimensions,
            batch_size=batch_size,
            client=client,
        )
        self.base_url = resolved_base_url
        self.name = f"aliyun:{model}"
