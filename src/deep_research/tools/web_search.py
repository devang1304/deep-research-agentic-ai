"""Web search via a self-hosted SearXNG instance."""

from dataclasses import dataclass

import httpx

from deep_research.config import Settings, get_settings
from deep_research.logging import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class SearchResult:
    """A single web search result."""

    title: str
    url: str
    snippet: str


class WebSearchClient:
    """Queries a local SearXNG instance for web search results."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()

    def search(self, query: str, max_results: int | None = None) -> list[SearchResult]:
        """Return up to `max_results` search results for `query`."""
        limit = max_results or self._settings.max_search_results
        params = {"q": query, "format": "json"}

        try:
            response = httpx.get(
                f"{self._settings.searxng_url}/search",
                params=params,
                timeout=30.0,
            )
            response.raise_for_status()
        except httpx.HTTPError:
            logger.exception("SearXNG search failed for query=%r", query)
            return []

        payload = response.json()
        results = []
        for item in payload.get("results", [])[:limit]:
            results.append(
                SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    snippet=item.get("content", ""),
                )
            )
        return results
