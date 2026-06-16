"""LangGraph wiring for the deep research agent."""

from functools import lru_cache

from langgraph.graph import END, StateGraph
from langgraph.graph.state import CompiledStateGraph

from deep_research.agents.citation import citation_node
from deep_research.agents.nodes import (
    plan_node,
    react_plan_node,
    react_step_node,
    reconstruct_node,
    reflect_node,
    research_node,
    route_after_reconstruct,
    route_after_reflect,
    route_after_step,
    synthesize_node,
    synthesize_workspace_node,
    tool_node,
)
from deep_research.agents.orchestrator import (
    fan_out_subagents,
    lead_synthesize_node,
    orchestrator_plan_node,
    subagent_node,
)
from deep_research.agents.state import ResearchState
from deep_research.config import Settings, get_settings


def recursion_limit_for(settings: Settings) -> int:
    """Graph recursion budget: plan + (react_step, tool, reconstruct) * rounds + tail."""
    return settings.max_rounds * 4 + 10


def _wire_terminus(graph: StateGraph, synthesis_node: str, settings: Settings) -> None:
    """Wire `synthesis_node -> [citation] -> END`, shared by react & orchestrator graphs."""
    if settings.citation_pass:
        graph.add_node("citation", citation_node)
        graph.add_edge(synthesis_node, "citation")
        graph.add_edge("citation", END)
    else:
        graph.add_edge(synthesis_node, END)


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


def _build_react_loop(graph: StateGraph, synthesize_target: str) -> None:
    """Wire the shared renewable-context loop: plan -> react_step -> tool -> reconstruct.

    The `synthesize` branch of both routers is sent to `synthesize_target` — a
    `synthesize` node for a full run, or `END` for the subagent researcher loop.
    """
    graph.add_node("plan", react_plan_node)
    graph.add_node("react_step", react_step_node)
    graph.add_node("tool", tool_node)
    graph.add_node("reconstruct", reconstruct_node)

    graph.set_entry_point("plan")
    graph.add_edge("plan", "react_step")
    graph.add_conditional_edges(
        "react_step",
        route_after_step,
        {"tool": "tool", "synthesize": synthesize_target},
    )
    graph.add_edge("tool", "reconstruct")
    graph.add_conditional_edges(
        "reconstruct",
        route_after_reconstruct,
        {"react_step": "react_step", "synthesize": synthesize_target},
    )


def build_react_graph() -> CompiledStateGraph:
    """Build and compile the renewable-context ReAct research graph.

    Flow: plan -> [react_step -> tool -> reconstruct]* -> synthesize -> END.
    The agent keeps an evolving `workspace` (compressed memory) and discards raw
    observations each round, so the reasoning context stays bounded regardless of
    how many rounds it runs.
    """
    graph = StateGraph(ResearchState)
    graph.add_node("synthesize", synthesize_workspace_node)
    _build_react_loop(graph, "synthesize")
    _wire_terminus(graph, "synthesize", get_settings())
    return graph.compile()


def build_researcher_graph() -> CompiledStateGraph:
    """Build the react loop WITHOUT final synthesis/citation.

    Used by orchestrator subagents: each returns its distilled `workspace` and
    `sources`, and the lead agent does a single consolidated synthesis. Ending
    the loop at END (instead of a synthesize node) avoids a wasted report
    generation per subagent.
    """
    graph = StateGraph(ResearchState)
    _build_react_loop(graph, END)
    return graph.compile()


def build_orchestrator_graph() -> CompiledStateGraph:
    """Build the orchestrator-worker graph.

    Flow: orchestrator_plan -> (parallel subagents via Send) -> lead_synthesize
    -> [citation] -> END. Each subagent runs its own researcher loop.
    """
    settings = get_settings()
    graph = StateGraph(ResearchState)

    graph.add_node("orchestrator_plan", orchestrator_plan_node)
    graph.add_node("subagent", subagent_node)
    graph.add_node("lead_synthesize", lead_synthesize_node)

    graph.set_entry_point("orchestrator_plan")
    graph.add_conditional_edges("orchestrator_plan", fan_out_subagents, ["subagent"])
    graph.add_edge("subagent", "lead_synthesize")

    _wire_terminus(graph, "lead_synthesize", settings)

    return graph.compile()


@lru_cache
def get_graph() -> CompiledStateGraph:
    """Return a cached compiled linear research graph."""
    return build_graph()


@lru_cache
def get_react_graph() -> CompiledStateGraph:
    """Return a cached compiled react research graph."""
    return build_react_graph()


@lru_cache
def get_researcher_graph() -> CompiledStateGraph:
    """Return a cached compiled researcher-only graph (for subagents)."""
    return build_researcher_graph()


@lru_cache
def get_orchestrator_graph() -> CompiledStateGraph:
    """Return a cached compiled orchestrator-worker graph."""
    return build_orchestrator_graph()


def get_engine_graph() -> CompiledStateGraph:
    """Return the compiled graph for the currently configured engine.

    Note: heavy mode is not a graph (it runs rollouts in `heavy.run_heavy`); this
    returns the react/orchestrator/linear graph and is used for both `run_research`
    and the streaming API endpoint.
    """
    settings = get_settings()
    if settings.agent_engine == "react":
        return get_orchestrator_graph() if settings.orchestrator else get_react_graph()
    return get_graph()


def run_research(query: str, corpus: str | None = None) -> ResearchState:
    """Run the configured research engine synchronously and return final state.

    Dispatches to the react engine or the legacy linear engine based on
    `settings.agent_engine`.
    """
    settings = get_settings()
    initial_state: ResearchState = {"query": query, "corpus": corpus}

    if settings.agent_engine == "react" and settings.heavy_mode:
        from deep_research.agents.heavy import run_heavy

        return run_heavy(query, corpus)

    graph = get_engine_graph()
    result = graph.invoke(initial_state, config={"recursion_limit": recursion_limit_for(settings)})
    return result  # type: ignore[return-value]
