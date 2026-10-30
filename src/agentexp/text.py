"""Tokenization shared by lexical search and the hashing embedder."""

from __future__ import annotations

import re

_TOKEN = re.compile(r"\w+", re.UNICODE)

# Function words match nearly every key and would pull unrelated units into the pool.
STOPWORDS = frozenset(
    [
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "do",
        "does",
        "for",
        "from",
        "has",
        "have",
        "how",
        "i",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "not",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "then",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "with",
        "without",
        "you",
        "your",
    ]
)


def content_words(text: str) -> list[str]:
    """Lowercased word tokens without stopwords, in order."""
    return [w for w in (t.lower() for t in _TOKEN.findall(text)) if w not in STOPWORDS]
