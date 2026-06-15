"""LangGraph wiring for the deep research agent."""

from functools import lru_cache

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from deep_research.agents.nodes import (
    plan_node,
    reflect_node,
    research_node,
    route_after_reflect,
    synthesize_node,
)
from deep_research.agents.state import ResearchState


def build_graph() -> CompiledStateGraph:
    """Build and compile the research StateGraph.

    Flow: plan -> research -> reflect -> (research | synthesize) -> END
    """
    graph = StateGraph(ResearchState)

    graph.add_node("plan", plan_node)
    graph.add_node("research", research_node)
    graph.add_node("reflect", reflect_node)
    graph.add_node("synthesize", synthesize_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "reflect")
    graph.add_conditional_edges(
        "reflect",
        route_after_reflect,
        {"research": "research", "synthesize": "synthesize"},
    )
    graph.add_edge("synthesize", END)

    return graph.compile()


@lru_cache
def get_graph() -> CompiledStateGraph:
    """Return a cached compiled research graph."""
    return build_graph()


def run_research(query: str, corpus: str | None = None) -> ResearchState:
    """Run the full research graph synchronously and return the final state."""
    graph = get_graph()
    initial_state: ResearchState = {"query": query, "corpus": corpus}
    result = graph.invoke(initial_state)
    return result  # type: ignore[return-value]
