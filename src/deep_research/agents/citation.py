"""Citation pass: ground the final report in the recorded source registry.

This runs after synthesis. An LLM editor rewrites the report so every claim is
cited with a URL from the registry, and a deterministic post-step strips any
markdown link whose URL is not in the registry (defense against hallucinated
citations the model may still emit).
"""

import re

from deep_research.agents.prompts import (
    CITATION_SYSTEM_PROMPT,
    CITATION_USER_TEMPLATE,
    format_sources_list,
)
from deep_research.agents.state import ResearchState
from deep_research.config import get_settings
from deep_research.llm.client import get_llm_client
from deep_research.logging import get_logger

logger = get_logger(__name__)

_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")


def strip_unknown_links(report: str, known_urls: set[str]) -> str:
    """Replace markdown links whose URL is not in `known_urls` with plain text.

    The "Sources" list and any in-text citation pointing at a URL the agent
    never actually saw are demoted to plain text, so a reader can trust that
    every remaining link is one the agent retrieved.
    """

    def _replace(match: re.Match) -> str:
        text, url = match.group(1), match.group(2)
        return match.group(0) if url in known_urls else text

    return _MARKDOWN_LINK.sub(_replace, report)


def citation_node(state: ResearchState) -> dict:
    """Validate and tighten citations in the final report."""
    settings = get_settings()
    report = state.get("report", "")
    sources = state.get("sources", [])
    known_urls = {s["url"] for s in sources if s.get("url")}

    if not report or not known_urls:
        return {"report": strip_unknown_links(report, known_urls)}

    client = get_llm_client()
    messages = [
        {"role": "system", "content": CITATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": CITATION_USER_TEMPLATE.format(
                report=report,
                sources_list=format_sources_list(sources),
            ),
        },
    ]
    try:
        revised = client.chat(messages, temperature=0.0, max_tokens=settings.synthesis_max_tokens)
    except Exception:
        logger.exception("Citation pass failed; keeping unrevised report")
        revised = report

    revised = revised.strip() or report
    return {"report": strip_unknown_links(revised, known_urls)}
