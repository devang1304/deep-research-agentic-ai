"""Node implementations for the deep research LangGraph."""

from deep_research.agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_TEMPLATE,
    REFLECT_SYSTEM_PROMPT,
    REFLECT_USER_TEMPLATE,
    SYNTHESIS_SYSTEM_PROMPT,
    SYNTHESIS_USER_TEMPLATE,
    format_findings_summary,
    format_findings_text,
)
from deep_research.agents.state import Finding, ResearchState
from deep_research.config import get_settings
from deep_research.llm.client import get_llm_client
from deep_research.logging import get_logger
from deep_research.tools.browser import fetch_page_text
from deep_research.tools.local_rag import retrieve
from deep_research.tools.web_search import WebSearchClient

logger = get_logger(__name__)


def _parse_numbered_list(text: str) -> list[str]:
    """Parse a numbered/bulleted list response into plain strings."""
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip leading markers like "1.", "1)", "-", "*"
        for sep in (". ", ") ", "- ", "* "):
            if sep in line[:4]:
                line = line.split(sep, 1)[1]
                break
        items.append(line.strip())
    return [item for item in items if item]


def plan_node(state: ResearchState) -> dict:
    """Decompose the research query into a set of sub-questions."""
    settings = get_settings()
    client = get_llm_client()

    messages = [
        {
            "role": "system",
            "content": PLANNER_SYSTEM_PROMPT.format(max_subquestions=settings.max_subquestions),
        },
        {"role": "user", "content": PLANNER_USER_TEMPLATE.format(query=state["query"])},
    ]
    response = client.chat(messages)
    sub_questions = _parse_numbered_list(response)[: settings.max_subquestions]

    if not sub_questions:
        sub_questions = [state["query"]]

    logger.info("Planned %d sub-questions", len(sub_questions))
    return {
        "plan": sub_questions,
        "pending_questions": list(sub_questions),
        "iteration": 0,
        "max_iterations": settings.max_research_iterations,
        "findings": [],
    }


def research_node(state: ResearchState) -> dict:
    """Research the next pending sub-question via web search and/or local RAG."""
    settings = get_settings()
    pending = list(state.get("pending_questions", []))
    if not pending:
        return {"iteration": state.get("iteration", 0) + 1}

    sub_question = pending.pop(0)
    findings: list[Finding] = []

    # Local document retrieval, if a corpus was specified.
    corpus = state.get("corpus")
    if corpus:
        for chunk in retrieve(sub_question, corpus, k=3):
            findings.append(
                Finding(
                    sub_question=sub_question,
                    source=chunk.source,
                    url="",
                    content=chunk.text,
                )
            )

    # Web search + page fetch.
    search_client = WebSearchClient(settings)
    for result in search_client.search(sub_question):
        content = fetch_page_text(result.url) or result.snippet
        findings.append(
            Finding(
                sub_question=sub_question,
                source=result.title or result.url,
                url=result.url,
                content=content,
            )
        )

    logger.info("Researched sub-question %r -> %d findings", sub_question, len(findings))
    return {
        "pending_questions": pending,
        "findings": findings,
        "iteration": state.get("iteration", 0) + 1,
    }


def reflect_node(state: ResearchState) -> dict:
    """Decide whether enough research has been done to write the report."""
    pending = state.get("pending_questions", [])
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", get_settings().max_research_iterations)

    if not pending or iteration >= max_iterations:
        return {"should_continue": False}

    client = get_llm_client()
    messages = [
        {"role": "system", "content": REFLECT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": REFLECT_USER_TEMPLATE.format(
                query=state["query"],
                findings_summary=format_findings_summary(state.get("findings", [])),
                pending_questions=", ".join(pending),
            ),
        },
    ]
    response = client.chat(messages, temperature=0.0).strip().upper()
    should_continue = response.startswith("CONTINUE")

    logger.info("Reflection: %s (iteration %d/%d)", response, iteration, max_iterations)
    return {"should_continue": should_continue}


def synthesize_node(state: ResearchState) -> dict:
    """Write the final markdown report from all gathered findings."""
    client = get_llm_client()
    messages = [
        {"role": "system", "content": SYNTHESIS_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": SYNTHESIS_USER_TEMPLATE.format(
                query=state["query"],
                findings_text=format_findings_text(state.get("findings", [])),
            ),
        },
    ]
    report = client.chat(messages, temperature=0.3, max_tokens=4096)
    return {"report": report}


def route_after_reflect(state: ResearchState) -> str:
    """Conditional edge: loop back to research, or proceed to synthesis."""
    if state.get("should_continue") and state.get("pending_questions"):
        return "research"
    return "synthesize"
