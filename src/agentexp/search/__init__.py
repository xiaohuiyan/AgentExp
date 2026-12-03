"""External web search: a source the agent may consult besides the experience library.

Search results are not experience. They are handed to the agent as reference material for one
answer, kept with the session that used them, and never become units, relations, or usage of
units (design.md section 14)."""

from agentexp.search.base import (
    SearchError,
    SearchResult,
    WebSearch,
    render_sources,
    search_query,
    web_search,
)
from agentexp.search.tavily import TavilySearch

SEARCH_PROVIDERS = ("tavily",)


def search_from_spec(provider: str | None, **kw) -> WebSearch | None:
    """The search provider a name gives; empty or ``none`` means no web search."""
    name = (provider or "").strip().lower()
    if name in ("", "none"):
        return None
    if name == "tavily":
        return TavilySearch(**kw)
    raise SearchError(f"unknown search provider: {provider}")


__all__ = [
    "SEARCH_PROVIDERS",
    "SearchError",
    "SearchResult",
    "TavilySearch",
    "WebSearch",
    "render_sources",
    "search_from_spec",
    "search_query",
    "web_search",
]
