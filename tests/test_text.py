"""Tokenization for BM25: English words, Chinese words, and the index migration."""

import sqlite3

from helpers import admit

from agentexp.model import Condition, Conditions, ExperienceUnit, Lesson
from agentexp.store import SQLiteGraphStore
from agentexp.store.sqlite import SCHEMA_VERSION
from agentexp.text import content_words, normalize_ref
from agentexp.utilization.context import Query
from agentexp.utilization.retrieval import Retriever


def chinese_unit() -> ExperienceUnit:
    return ExperienceUnit(
        guidance=Lesson(text="修复依赖缺失：先检查 pyproject.toml 中声明的依赖。"),
        conditions=Conditions(
            when="测试在导入时因 ModuleNotFoundError 失败",
            items=[Condition(kind="environment", statement="可以检查环境")],
        ),
        evidence=[],
        types=["success"],
    )


def test_english_tokens_are_lowercased_and_stopwords_dropped():
    assert content_words("The ModuleNotFoundError in tests") == ["modulenotfounderror", "tests"]


def test_chinese_text_is_segmented_and_function_words_dropped():
    words = content_words("修复 Python 测试失败的编码智能体")
    assert "python" in words
    assert "的" not in words
    joined = "".join(words)
    assert "编码" in joined and "智能" in joined  # word boundaries may differ by segmenter


def test_chinese_guidance_is_found_by_bm25_without_an_embedder():
    store = SQLiteGraphStore(":memory:")
    unit = chinese_unit()
    admit(store, unit)
    hits = Retriever(store, None).retrieve(Query(task="导入时 ModuleNotFoundError 导致测试失败"))
    assert unit.id in [c.unit.id for c in hits]


def test_a_version_1_library_is_reindexed_for_word_segmented_fts(tmp_path):
    path = tmp_path / "old.db"
    store = SQLiteGraphStore(path)
    unit = chinese_unit()
    admit(store, unit)
    store.close()
    # Simulate a version-1 file: FTS holds the raw key text, and the version says so.
    conn = sqlite3.connect(path)
    conn.execute("UPDATE meta SET value = '1' WHERE key = 'schema_version'")
    conn.execute("DELETE FROM keys_fts")
    conn.execute(
        "INSERT INTO keys_fts (text, unit_id) SELECT text, unit_id FROM keys WHERE kind = 'guidance'"
    )
    conn.commit()
    conn.close()

    store = SQLiteGraphStore(path)
    assert store.get_meta("schema_version") == SCHEMA_VERSION
    # Unsegmented raw text would not contain the bigram/word "依赖" as a separate token.
    assert unit.id in [unit_id for unit_id, _ in store.search_lexical("依赖")]
    store.close()


def test_fts_reindexes_automatically_when_segmenter_meta_changes(tmp_path):
    path = tmp_path / "seg.db"
    store = SQLiteGraphStore(path)
    unit = chinese_unit()
    admit(store, unit)
    store.close()

    conn = sqlite3.connect(path)
    conn.execute("UPDATE meta SET value = 'stale' WHERE key = 'fts_segmenter'")
    conn.execute("DELETE FROM keys_fts")
    conn.commit()
    conn.close()

    reopened = SQLiteGraphStore(path)
    try:
        assert reopened.get_meta("fts_segmenter") != "stale"
        assert unit.id in [unit_id for unit_id, _ in reopened.search_lexical("依赖")]
    finally:
        reopened.close()


def test_normalize_ref_strips_echoed_brackets():
    assert [normalize_ref(r) for r in ("U1", "[U1]", " e3 ", "(N2)")] == ["U1", "U1", "E3", "N2"]
