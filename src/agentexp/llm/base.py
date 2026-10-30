"""Provider-neutral LLM and embedding interfaces, plus deterministic stand-ins for tests and
offline use."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Protocol, TypeVar

import numpy as np
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The model could not produce a usable response (refusal, exhausted script, ...)."""


class LLM(Protocol):
    name: str

    def complete(
        self, prompt: str, *, system: str | None = None, max_tokens: int | None = None
    ) -> str: ...


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


_FENCED = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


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
        text = llm.complete(current, system=system)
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


_WORD = re.compile(r"\w+", re.UNICODE)


@dataclass
class HashEmbedder:
    """Feature-hashed bag of words and bigrams. Deterministic and offline; a stand-in for a
    real embedding model, good enough to match error signatures and shared wording."""

    dim: int = 256
    name: str = "hash"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(t) for t in texts]

    def _embed_one(self, text: str) -> list[float]:
        vec = np.zeros(self.dim, dtype=np.float64)
        words = [w.lower() for w in _WORD.findall(text)]
        features = [(w, 1.0) for w in words]
        features += [(f"{a} {b}", 0.5) for a, b in zip(words, words[1:], strict=False)]
        for feature, weight in features:
            h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "big")
            vec[h % self.dim] += weight if (h >> 40) & 1 else -weight
        norm = np.linalg.norm(vec)
        return (vec / norm if norm else vec).tolist()
