"""Provider-neutral LLM and embedding interfaces, plus deterministic stand-ins for tests and
offline use."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

from pydantic import BaseModel, ValidationError

from agentexp.cost import record_embedding, record_llm_call

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a usable response (refusal, exhausted script, ...)."""


class LLM(Protocol):
    """``complete`` returns the text. A provider that knows what a call used sets
    ``last_usage = (input_tokens, output_tokens)`` after it, for cost accounting."""

    name: str

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str: ...


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def complete(llm: LLM, prompt: str, *, system: str | None = None) -> str:
    """Call the model and report the call to any open cost meter, failed calls included."""
    if hasattr(llm, "last_usage"):
        llm.last_usage = None  # a provider that fails mid-call must not report the last one
    started = time.perf_counter()
    try:
        return llm.complete(prompt, system=system)
    finally:
        record_llm_call(llm, time.perf_counter() - started)


LEXICAL = "bm25"
"""Name recorded for a library without an embedder: retrieval is BM25 over index keys only."""


def embedder_name(embedder: Embedder | None) -> str:
    return embedder.name if embedder is not None else LEXICAL


def embed(embedder: Embedder, texts: Sequence[str]) -> list[list[float]]:
    """Embed and report the call to any open cost meter. Without an embedder (lexical
    retrieval) nothing calls this."""
    started = time.perf_counter()
    try:
        return embedder.embed(texts)
    finally:
        record_embedding(len(texts), time.perf_counter() - started)


def complete_json(
    llm: LLM,
    prompt: str,
    schema: type[T],
    *,
    system: str | None = None,
    retries: int = 1,
) -> T | None:
    """Ask for a JSON object matching ``schema``, retrying with the validation error.

    Returns ``None`` if the response is still invalid after ``retries``."""
    request = (
        f"{prompt}\n\nRespond with only a JSON object that matches this JSON schema:\n"
        f"{json.dumps(schema.model_json_schema(), separators=(',', ':'))}"
    )
    current = request
    for attempt in range(retries + 1):
        text = complete(llm, current, system=system)
        try:
            return schema.model_validate(json.loads(_extract_json(text)))
        except (ValueError, ValidationError) as exc:
            if attempt == retries:
                return None
            current = (
                f"{request}\n\nYour previous response was invalid: {str(exc)[:500]}\n"
                f"Previous response:\n{text[:2000]}\n\nRespond again with only the JSON object."
            )
    return None


def _extract_json(text: str) -> str:
    match = _FENCED.search(text)
    if match:
        return match.group(1)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the response")
    return text[start : end + 1]


@dataclass
class Call:
    prompt: str
    system: str | None


@dataclass
class ScriptedLLM:
    """Replays fixed responses, or answers with a function of the prompt. Records every call."""

    responses: Sequence[str] | Callable[[str], str]
    name: str = "scripted"
    calls: list[Call] = field(default_factory=list)

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str:
        self.calls.append(Call(prompt, system))
        if callable(self.responses):
            return self.responses(prompt)
        index = len(self.calls) - 1
        if index >= len(self.responses):
            raise LLMError("ScriptedLLM has no response left")
        return self.responses[index]
