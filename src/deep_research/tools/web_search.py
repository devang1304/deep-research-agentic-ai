"""Web search via a self-hosted SearXNG instance."""

from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

from deep_research.config import Settings, get_settings
from deep_research.logging import get_logger

logger = get_logger(__name__)

# Lightweight source-quality heuristics. Authoritative/primary domains are
# boosted; SEO/content-farm domains are demoted. This is deliberately small and
# transparent rather than a learned ranker.
_PREFERRED_SUFFIXES = (".gov", ".edu", ".int", ".mil")
_PREFERRED_DOMAINS = frozenset(
    {
        "wikipedia.org",
        "britannica.com",
        "nature.com",
        "science.org",
        "arxiv.org",
        "ncbi.nlm.nih.gov",
        "who.int",
        "reuters.com",
        "apnews.com",
        "bbc.com",
        "ourworldindata.org",
        "oecd.org",
        "worldbank.org",
        "imf.org",
    }
)
_DEMOTED_DOMAINS = frozenset(
    {
        "pinterest.com",
        "quora.com",
        "answers.com",
        "ehow.com",
        "wikihow.com",
        "facebook.com",
        "instagram.com",
        "tiktok.com",
    }
)
_MAX_PER_DOMAIN = 2


@dataclass(frozen=True)
class SearchResult:
    """A single web search result."""

    title: str
    url: str
    snippet: str


def _domain(url: str) -> str:
    netloc = urlparse(url).netloc.lower()
    return netloc[4:] if netloc.startswith("www.") else netloc


def _matches(domain: str, registrable: frozenset[str]) -> bool:
    """True if `domain` equals or is a subdomain of any entry (e.g. en.wikipedia.org)."""
    return any(domain == d or domain.endswith("." + d) for d in registrable)


def _score_domain(domain: str) -> int:
    """Higher is better. Boost authoritative/primary domains, demote farms."""
    if _matches(domain, _DEMOTED_DOMAINS):
        return -1
    if domain.endswith(_PREFERRED_SUFFIXES) or _matches(domain, _PREFERRED_DOMAINS):
        return 2
    return 1


def _source_score(url: str) -> int:
    """Source-quality score for a URL (parses the domain, then scores it)."""
    return _score_domain(_domain(url))


def _rank_results(results: list[SearchResult], limit: int) -> list[SearchResult]:
    """Rank by source quality, cap per-domain repeats, and truncate to limit.

    Ranking is stable, so the search engine's original ordering breaks ties. Each
    URL's domain is parsed once and reused for both scoring and the per-domain cap.
    """
    domains = [_domain(r.url) for r in results]
    indices = sorted(range(len(results)), key=lambda i: (-_score_domain(domains[i]), i))

    per_domain: dict[str, int] = {}
    deduped: list[SearchResult] = []
    for i in indices:
        domain = domains[i]
        count = per_domain.get(domain, 0)
        if count >= _MAX_PER_DOMAIN:
            continue
        per_domain[domain] = count + 1
        deduped.append(results[i])
        if len(deduped) >= limit:
            break
    return deduped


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
        # Pull a larger candidate pool than `limit` so ranking/dedup has room to
        # promote authoritative sources before we truncate.
        candidates = [
            SearchResult(
                title=item.get("title", ""),
                url=item.get("url", ""),
                snippet=item.get("content", ""),
            )
            for item in payload.get("results", [])[: max(limit * 3, limit)]
            if item.get("url")
        ]
        return _rank_results(candidates, limit)
