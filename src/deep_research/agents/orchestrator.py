"""Orchestrator-worker engine: a lead agent fans research out to parallel subagents.

The lead decomposes the query into independent sub-questions (scaled to
complexity, capped at `max_subagents`), runs a renewable-context researcher loop
for each in parallel via LangGraph's ``Send`` map primitive, then consolidates
the subagents' distilled workspaces into one report. Running on a single vllm
server, the concurrent subagent calls benefit from continuous batching.
"""

from langgraph.types import Send

from deep_research.agents.nodes import _parse_numbered_list, generate_report
from deep_research.agents.prompts import (
    LEAD_SYNTHESIS_SYSTEM,
    LEAD_SYNTHESIS_USER,
    ORCHESTRATOR_PLAN_SYSTEM,
    ORCHESTRATOR_PLAN_USER,
    format_sources_list,
)
from deep_research.agents.state import ResearchState
from deep_research.config import get_settings
from deep_research.llm.client import get_llm_client
from deep_research.logging import get_logger

logger = get_logger(__name__)


def orchestrator_plan_node(state: ResearchState) -> dict:
    """Lead step: decompose the query into 1..max_subagents sub-questions."""
    settings = get_settings()
    client = get_llm_client()
    messages = [
        {
            "role": "system",
            "content": ORCHESTRATOR_PLAN_SYSTEM.format(max_subagents=settings.max_subagents),
        },
        {"role": "user", "content": ORCHESTRATOR_PLAN_USER.format(query=state["query"])},
    ]
    response = client.chat(messages, temperature=0.2)
    sub_questions = _parse_numbered_list(response)[: settings.max_subagents]
    if not sub_questions:
        sub_questions = [state["query"]]

    logger.info("Orchestrator planned %d subagent(s)", len(sub_questions))
    return {"plan": sub_questions}


def fan_out_subagents(state: ResearchState) -> list[Send]:
    """Conditional edge: dispatch one parallel subagent per sub-question."""
    corpus = state.get("corpus")
    query = state["query"]
    return [
        Send("subagent", {"sub_question": sub_question, "query": query, "corpus": corpus})
        for sub_question in state.get("plan", [query])
    ]


def subagent_node(state: ResearchState) -> dict:
    """Run a researcher loop for one sub-question; return its workspace + sources."""
    # Lazy import to avoid a circular import with graph.py.
    from deep_research.agents.graph import get_researcher_graph, recursion_limit_for

    settings = get_settings()
    sub_question = state.get("sub_question", state["query"])
    researcher = get_researcher_graph()
    recursion_limit = recursion_limit_for(settings)
    result = researcher.invoke(
        {"query": sub_question, "corpus": state.get("corpus")},
        config={"recursion_limit": recursion_limit},
    )

    workspace = result.get("workspace", "")
    block = f"### Sub-question: {sub_question}\n{workspace}"
    return {"sub_workspaces": [block], "sources": result.get("sources", [])}


def lead_synthesize_node(state: ResearchState) -> dict:
    """Consolidate all subagent workspaces into the final report."""
    workspaces = "\n\n---\n\n".join(state.get("sub_workspaces", []))
    report = generate_report(
        LEAD_SYNTHESIS_SYSTEM,
        LEAD_SYNTHESIS_USER.format(
            query=state["query"],
            workspaces=workspaces or "(no findings)",
            sources_list=format_sources_list(state.get("sources", [])),
        ),
    )
    return {"report": report}
