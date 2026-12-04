"""Tokenization shared by lexical (BM25) search, similarity checks, and the overlap heuristics.

Latin-script text is split on word characters. CJK runs are segmented into words with ``jieba``
when it is installed; otherwise each run is split into overlapping character bigrams, which
still lets BM25 match Chinese terms without a dictionary.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable

_CJK = r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
_CJK_RUN = re.compile(f"[{_CJK}]+")
_TOKEN = re.compile(f"[{_CJK}]+|(?:(?![{_CJK}])\\w)+")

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

# Chinese function words, for the same reason as the English list above.
STOPWORDS = STOPWORDS | frozenset(
    [
        "的",
        "了",
        "是",
        "在",
        "和",
        "与",
        "或",
        "及",
        "等",
        "也",
        "都",
        "就",
        "而",
        "对",
        "把",
        "被",
        "着",
        "这",
        "那",
        "其",
    ]
)

_segmenter: Callable[[str], list[str]] | None = None


def _jieba_segmenter() -> Callable[[str], list[str]]:
    """``jieba`` search-mode segmentation if it is installed, else character bigrams."""
    global _segmenter
    segmenter = _segmenter
    if segmenter is None:
        try:
            import jieba  # pyright: ignore[reportMissingImports]  # optional
        except ImportError:
            segmenter = _bigrams
        else:
            jieba.setLogLevel(logging.WARNING)
            segmenter = jieba.lcut_for_search
        _segmenter = segmenter
    return segmenter


def _bigrams(run: str) -> list[str]:
    if len(run) == 1:
        return [run]
    return [run[i : i + 2] for i in range(len(run) - 1)]


def content_words(text: str) -> list[str]:
    """Lowercased word tokens without stopwords, in order. CJK runs are segmented into words."""
    segment = _jieba_segmenter()
    words: list[str] = []
    for token in _TOKEN.findall(text.lower()):
        words.extend(segment(token) if _CJK_RUN.fullmatch(token) else [token])
    return [w.strip() for w in words if w.strip() and w.strip() not in STOPWORDS]
