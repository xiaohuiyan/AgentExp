"""Web search, offline: the Tavily client over a fake HTTP opener, the query and prompt
helpers, and cost accounting."""

import io
import json
import urllib.error

import pytest

from agentexp.cost import meter
from agentexp.search import (
    SearchError,
    SearchResult,
    TavilySearch,
    render_sources,
    search_from_spec,
    search_query,
    web_search,
)


class Reply(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def opener(payload, sent):
    def open_(request, timeout):
        sent.append((request, timeout))
        if isinstance(payload, Exception):
            raise payload
        return Reply(payload if isinstance(payload, bytes) else json.dumps(payload).encode())

    return open_


def test_tavily_sends_the_query_with_the_key_and_reads_results():
    sent = []
    reply = {
        "results": [
            {"title": "Packaging", "url": "https://example.org/p", "content": "pip install -e .",
             "score": 0.9},
            {"title": "no url"},
            {"url": "https://example.org/q", "content": "", "score": "high"},
        ]
    }
    search = TavilySearch("tvly-test", opener=opener(reply, sent))
    results = search.search("missing yaml module", 3)
    request, _ = sent[0]
    body = json.loads(request.data)
    assert request.get_header("Authorization") == "Bearer tvly-test"
    assert body["query"] == "missing yaml module" and body["max_results"] == 3
    assert body["include_answer"] is False
    assert [r.url for r in results] == ["https://example.org/p", "https://example.org/q"]
    assert results[0].score == 0.9 and results[1].score is None


@pytest.mark.parametrize(
    "payload",
    [
        urllib.error.HTTPError("u", 401, "unauthorized", {}, None),
        urllib.error.URLError("offline"),
        b"<html>",
        {"detail": "no results key"},
    ],
)
def test_tavily_failures_raise_search_errors_without_the_key(payload):
    search = TavilySearch("tvly-secret", opener=opener(payload, []))
    with pytest.raises(SearchError) as exc:
        search.search("q")
    assert "tvly-secret" not in str(exc.value)


def test_tavily_needs_a_key(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with pytest.raises(SearchError, match="TAVILY_API_KEY"):
        TavilySearch()
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-env")
    assert isinstance(search_from_spec("tavily"), TavilySearch)
    assert search_from_spec("") is None and search_from_spec("none") is None
    with pytest.raises(SearchError):
        search_from_spec("bing")


def test_queries_are_cut_at_a_word_boundary():
    assert search_query("  fix\n the   build ") == "fix the build"
    long = "word " * 200
    query = search_query(long)
    assert len(query) <= 400 and query.endswith("word")


def test_sources_are_numbered_and_trimmed():
    results = [
        SearchResult(title="A", url="https://a.example", content="x" * 2000),
        SearchResult(url="https://b.example", content="short"),
    ]
    block = render_sources(results, limit=100)
    assert block.startswith("Web search results")
    assert "[1] A\nhttps://a.example" in block and "[2] https://b.example" in block
    assert "x" * 101 not in block
    assert render_sources([]) == ""


def test_searches_are_counted_in_open_meters():
    class Fake:
        name = "fake"

        def search(self, query, max_results=5):
            return [SearchResult(url=f"https://e.example/{i}") for i in range(10)]

    with meter() as outer, meter() as inner:
        results = web_search(Fake(), "q", max_results=2)
    assert len(results) == 2
    assert inner.cost.search_calls == outer.cost.search_calls == 1
    assert (inner.cost + outer.cost).search_calls == 2
