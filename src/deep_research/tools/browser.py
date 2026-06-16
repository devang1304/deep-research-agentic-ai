"""Local page fetching with content extraction.

Two strategies (configurable via `browser_fetch_strategy`):

- ``http_first`` (default): fetch with a plain HTTP client first — fast, cheap,
  and thread-safe — and only fall back to a headless browser when the HTTP
  response yields too little extractable content (e.g. JS-rendered pages).
- ``always_browser``: always render with Chromium.

The Chromium instance is pooled across calls (launched lazily, reused, closed at
exit) instead of launched per URL, and browser access is serialized with a lock
so the parallel orchestrator can share it safely while HTTP fetches stay parallel.
"""

import atexit
import threading

import httpx
import trafilatura

from deep_research.config import get_settings
from deep_research.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_TIMEOUT_MS = 20_000
_MIN_CONTENT_CHARS = 200
_USER_AGENT = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)

_browser_lock = threading.Lock()
_playwright = None
_browser = None


def _extract(html: str | None, url: str) -> str | None:
    if not html:
        return None
    return trafilatura.extract(html, url=url, favor_recall=True)


def _http_fetch(url: str, timeout_s: float) -> str | None:
    """Fetch raw HTML with a plain HTTP client (fast path, thread-safe)."""
    try:
        response = httpx.get(
            url,
            timeout=timeout_s,
            follow_redirects=True,
            headers={"User-Agent": _USER_AGENT},
        )
        response.raise_for_status()
        return response.text
    except httpx.HTTPError:
        logger.debug("HTTP fetch failed, will consider browser fallback: %s", url)
        return None


def _reset_browser() -> None:
    global _playwright, _browser
    try:
        if _browser is not None:
            _browser.close()
        if _playwright is not None:
            _playwright.stop()
    except Exception:
        logger.debug("Error while resetting pooled browser", exc_info=True)
    finally:
        _browser = None
        _playwright = None


def _browser_fetch(url: str, timeout_ms: int) -> str | None:
    """Fetch rendered HTML via a pooled headless Chromium (serialized)."""
    global _playwright, _browser
    from playwright.sync_api import sync_playwright

    with _browser_lock:
        try:
            if _browser is None:
                _playwright = sync_playwright().start()
                _browser = _playwright.chromium.launch(headless=True)
            page = _browser.new_page()
            try:
                page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                return page.content()
            finally:
                page.close()
        except Exception:
            logger.exception("Browser fetch failed: %s", url)
            _reset_browser()  # drop a wedged browser so the next call relaunches
            return None


def fetch_page_text(url: str, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> str | None:
    """Fetch a URL and extract clean main-content text.

    Returns ``None`` if the page cannot be loaded or no main content can be
    extracted. The signature is unchanged from the original per-URL-browser
    implementation so callers need not change.
    """
    strategy = get_settings().browser_fetch_strategy

    if strategy == "http_first":
        extracted = _extract(_http_fetch(url, timeout_ms / 1000), url)
        if extracted and len(extracted) >= _MIN_CONTENT_CHARS:
            return extracted

    return _extract(_browser_fetch(url, timeout_ms), url)


atexit.register(_reset_browser)
