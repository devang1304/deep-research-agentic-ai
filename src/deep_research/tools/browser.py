"""Local headless-browser page fetching with content extraction."""

import trafilatura
from playwright.sync_api import sync_playwright

from deep_research.logging import get_logger

logger = get_logger(__name__)

_DEFAULT_TIMEOUT_MS = 20_000


def fetch_page_text(url: str, timeout_ms: int = _DEFAULT_TIMEOUT_MS) -> str | None:
    """Fetch a URL with a headless Chromium browser and extract clean text.

    Returns `None` if the page cannot be loaded or no main content can be
    extracted.
    """
    try:
        with sync_playwright() as playwright:
            browser = playwright.chromium.launch(headless=True)
            try:
                page = browser.new_page()
                page.goto(url, timeout=timeout_ms, wait_until="domcontentloaded")
                html = page.content()
            finally:
                browser.close()
    except Exception:
        logger.exception("Failed to fetch page: %s", url)
        return None

    extracted = trafilatura.extract(html, url=url, favor_recall=True)
    return extracted
