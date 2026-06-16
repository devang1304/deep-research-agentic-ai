"""Node implementations for the deep research LangGraph."""

import hashlib

from deep_research.agents.prompts import (
    PLANNER_SYSTEM_PROMPT,
    PLANNER_USER_TEMPLATE,
    REACT_SYSTEM_PROMPT,
    REACT_USER_TEMPLATE,
    RECONSTRUCT_SYSTEM_PROMPT,
    RECONSTRUCT_USER_TEMPLATE,
    REFLECT_SYSTEM_PROMPT,
    REFLECT_USER_TEMPLATE,
    SYNTHESIS_FROM_WORKSPACE_SYSTEM,
    SYNTHESIS_FROM_WORKSPACE_USER,
    SYNTHESIS_SYSTEM_PROMPT,
    SYNTHESIS_USER_TEMPLATE,
    format_findings_summary,
    format_findings_text,
    format_sources_list,
)
from deep_research.agents.state import Finding, ResearchState, SourceRef
from deep_research.config import get_settings
from deep_research.json_utils import extract_json_object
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
    report = client.chat(messages, temperature=0.3, max_tokens=get_settings().synthesis_max_tokens)
    return {"report": report}


def route_after_reflect(state: ResearchState) -> str:
    """Conditional edge: loop back to research, or proceed to synthesis."""
    if state.get("should_continue") and state.get("pending_questions"):
        return "research"
    return "synthesize"


# --- React engine (renewable-context, tool-integrated researcher) -----------

_VALID_ACTIONS = {"search", "fetch", "retrieve", "finish"}


def _source_id(key: str) -> str:
    """Stable short id for a source key (url or path)."""
    return hashlib.sha256(key.encode()).hexdigest()[:12]


def parse_action(text: str) -> dict:
    """Parse the JSON action object emitted by a react step, defensively.

    Falls back to treating the whole response as a search query if no valid
    action JSON can be recovered, so a malformed LLM response never stalls the
    loop.
    """
    data = extract_json_object(text)

    action = str(data.get("action", "")).strip().lower()
    if action not in _VALID_ACTIONS:
        return {"thought": "", "action": "search", "input": text.strip()[:200]}
    return {
        "thought": str(data.get("thought", "")),
        "action": action,
        "input": str(data.get("input", "")).strip(),
    }


def react_plan_node(state: ResearchState) -> dict:
    """Seed the workspace and counters for a react research run."""
    settings = get_settings()
    workspace = (
        "## Findings\n(none yet)\n\n"
        f"## Open questions\n- {state['query']}\n\n"
        "## Candidate sources\n(none yet)"
    )
    return {
        "workspace": workspace,
        "round": 0,
        "max_rounds": settings.max_rounds,
        "last_observation": "",
        "sources": [],
    }


def react_step_node(state: ResearchState) -> dict:
    """Reason over the current workspace and choose the next action."""
    settings = get_settings()
    client = get_llm_client()
    messages = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": REACT_USER_TEMPLATE.format(
                query=state["query"],
                workspace=state.get("workspace", ""),
                round=state.get("round", 0) + 1,
                max_rounds=state.get("max_rounds", settings.max_rounds),
                has_corpus=bool(state.get("corpus")),
            ),
        },
    ]
    response = client.chat(messages, temperature=0.1)
    action = parse_action(response)

    # Guard against premature finishing: a research agent must gather at least
    # one source before it is allowed to answer (otherwise small models answer
    # trivial queries from parametric memory with an empty, ungrounded workspace).
    if action["action"] == "finish" and not state.get("sources"):
        logger.info("Overriding premature finish (no evidence yet) -> search")
        action = {
            "thought": "Need to gather evidence before finishing.",
            "action": "search",
            "input": state["query"],
        }

    logger.info(
        "React round %d: action=%s input=%r",
        state.get("round", 0) + 1,
        action["action"],
        action["input"][:80],
    )
    return {"next_action": action}


def route_after_step(state: ResearchState) -> str:
    """Conditional edge: run the chosen tool, or stop and synthesize.

    Only `finish` ends the loop here; the round cap is enforced by
    `route_after_reconstruct`, which is the only path that increments `round`.
    """
    if state.get("next_action", {}).get("action") == "finish":
        return "synthesize"
    return "tool"


def tool_node(state: ResearchState) -> dict:
    """Execute the chosen action and return a raw observation + new sources."""
    settings = get_settings()
    action = state.get("next_action", {})
    kind = action.get("action", "")
    inp = action.get("input", "")
    observation = ""
    new_sources: list[SourceRef] = []

    if kind == "search":
        results = WebSearchClient(settings).search(inp)
        lines = []
        for result in results:
            new_sources.append(
                SourceRef(
                    id=_source_id(result.url),
                    title=result.title,
                    url=result.url,
                    snippet=result.snippet,
                )
            )
            lines.append(f"- {result.title} — {result.url}\n  {result.snippet}")
        observation = "Search results:\n" + ("\n".join(lines) if lines else "(no results)")

    elif kind == "fetch":
        text = (fetch_page_text(inp) or "")[: settings.fetch_chars_limit]
        if text:
            observation = f"Page content of {inp}:\n{text}"
            new_sources.append(
                SourceRef(id=_source_id(inp), title=inp, url=inp, snippet=text[:200])
            )
        else:
            observation = f"(could not fetch {inp})"

    elif kind == "retrieve":
        corpus = state.get("corpus")
        if corpus:
            lines = []
            for chunk in retrieve(inp, corpus, k=3):
                new_sources.append(
                    SourceRef(
                        id=_source_id(chunk.source),
                        title=chunk.source,
                        url="",
                        snippet=chunk.text[:200],
                    )
                )
                lines.append(f"- {chunk.source}: {chunk.text[:500]}")
            observation = "Local corpus results:\n" + (
                "\n".join(lines) if lines else "(no matches)"
            )
        else:
            observation = "(no local corpus available)"

    return {"last_observation": observation, "sources": new_sources}


def reconstruct_node(state: ResearchState) -> dict:
    """Fold the latest observation into the workspace, then discard the raw text.

    This is the "renewable context" step: the bounded workspace becomes the
    agent's memory while raw observations never re-enter the reasoning context.
    """
    settings = get_settings()
    action = state.get("next_action", {})
    client = get_llm_client()
    messages = [
        {
            "role": "system",
            "content": RECONSTRUCT_SYSTEM_PROMPT.format(max_words=settings.workspace_max_words),
        },
        {
            "role": "user",
            "content": RECONSTRUCT_USER_TEMPLATE.format(
                query=state["query"],
                workspace=state.get("workspace", ""),
                action=action.get("action", ""),
                action_input=action.get("input", ""),
                observation=state.get("last_observation", ""),
            ),
        },
    ]
    new_workspace = client.chat(messages, temperature=0.1).strip()
    return {
        "workspace": new_workspace or state.get("workspace", ""),
        "round": state.get("round", 0) + 1,
        "last_observation": "",
    }


def route_after_reconstruct(state: ResearchState) -> str:
    """Conditional edge: keep researching, or stop at the round cap."""
    if state.get("round", 0) >= state.get("max_rounds", get_settings().max_rounds):
        return "synthesize"
    return "react_step"


def generate_report(system_prompt: str, user_prompt: str) -> str:
    """Shared final-report generation used by every synthesis path.

    Centralizes the report-writing temperature and token budget so the react,
    orchestrator, and heavy synthesis steps stay consistent.
    """
    return get_llm_client().chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.3,
        max_tokens=get_settings().synthesis_max_tokens,
    )


def synthesize_workspace_node(state: ResearchState) -> dict:
    """Write the final report from the workspace + source registry (bounded)."""
    report = generate_report(
        SYNTHESIS_FROM_WORKSPACE_SYSTEM,
        SYNTHESIS_FROM_WORKSPACE_USER.format(
            query=state["query"],
            workspace=state.get("workspace", ""),
            sources_list=format_sources_list(state.get("sources", [])),
        ),
    )
    return {"report": report}
