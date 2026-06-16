"""Heavy mode: test-time scaling by parallel rollouts + cross-rollout synthesis.

Runs `heavy_rollouts` independent researcher loops over the same query (diverse
via sampling temperature), then consolidates their workspaces into one report.
This trades tokens for quality on hard queries (Tongyi DeepResearch "Heavy mode").
"""

from concurrent.futures import ThreadPoolExecutor

from deep_research.agents.citation import citation_node
from deep_research.agents.nodes import generate_report
from deep_research.agents.prompts import (
    LEAD_SYNTHESIS_SYSTEM,
    LEAD_SYNTHESIS_USER,
    format_sources_list,
)
from deep_research.agents.state import ResearchState, SourceRef, _dedup_sources
from deep_research.config import get_settings
from deep_research.logging import get_logger

logger = get_logger(__name__)


def run_heavy(query: str, corpus: str | None = None) -> ResearchState:
    """Run K parallel researcher rollouts and synthesize across them."""
    # Lazy import to avoid a circular import with graph.py.
    from deep_research.agents.graph import get_researcher_graph, recursion_limit_for

    settings = get_settings()
    researcher = get_researcher_graph()
    recursion_limit = recursion_limit_for(settings)
    k = max(1, settings.heavy_rollouts)

    def _rollout(_: int) -> dict:
        return researcher.invoke(
            {"query": query, "corpus": corpus},
            config={"recursion_limit": recursion_limit},
        )

    logger.info("Heavy mode: running %d parallel rollouts", k)
    with ThreadPoolExecutor(max_workers=k) as executor:
        rollouts = list(executor.map(_rollout, range(k)))

    workspaces: list[str] = []
    collected: list[SourceRef] = []
    for index, result in enumerate(rollouts):
        workspaces.append(f"### Rollout {index + 1}\n{result.get('workspace', '')}")
        collected.extend(result.get("sources", []))
    sources = _dedup_sources([], collected)  # dedup once across all rollouts

    report = generate_report(
        LEAD_SYNTHESIS_SYSTEM,
        LEAD_SYNTHESIS_USER.format(
            query=query,
            workspaces="\n\n---\n\n".join(workspaces) or "(no findings)",
            sources_list=format_sources_list(sources),
        ),
    )

    state: ResearchState = {
        "query": query,
        "corpus": corpus,
        "workspace": "\n\n".join(workspaces),
        "sources": sources,
        "report": report,
    }
    if settings.citation_pass:
        state["report"] = citation_node(state)["report"]
    return state
