"""Shared state passed between LangGraph nodes during a research run."""

from operator import add
from typing import Annotated

from typing_extensions import TypedDict


class Finding(TypedDict):
    """A single piece of evidence gathered while researching a sub-question."""

    sub_question: str
    source: str
    url: str
    content: str


class SourceRef(TypedDict):
    """A compact reference to a source seen during research.

    The registry holds only lightweight metadata (no full page text) so it can
    accumulate across many rounds without bloating the reasoning context. Raw
    content lives transiently in `last_observation` and is folded into the
    `workspace`, never retained here.
    """

    id: str
    title: str
    url: str
    snippet: str


def _dedup_sources(left: list[SourceRef], right: list[SourceRef]) -> list[SourceRef]:
    """Reducer that appends new sources, de-duplicating by URL (then id)."""
    seen = {(s.get("url") or s.get("id")) for s in left}
    merged = list(left)
    for source in right:
        key = source.get("url") or source.get("id")
        if key not in seen:
            seen.add(key)
            merged.append(source)
    return merged


class ResearchState(TypedDict, total=False):
    """State threaded through the research graph.

    The legacy linear engine accumulates `findings` (full content) via the `add`
    reducer. The react engine instead keeps a compact `sources` registry plus an
    evolving `workspace` string (compressed memory), discarding raw observations
    after each round so the reasoning context stays bounded.
    """

    query: str
    corpus: str | None

    # Linear-engine fields.
    plan: list[str]
    pending_questions: list[str]
    findings: Annotated[list[Finding], add]
    iteration: int
    max_iterations: int
    should_continue: bool

    # React-engine fields.
    workspace: str  # evolving compressed report ("renewable" reasoning context)
    round: int
    max_rounds: int
    last_observation: str  # transient raw tool output, folded into workspace then cleared
    next_action: dict  # the action chosen by the most recent react step
    sources: Annotated[list[SourceRef], _dedup_sources]

    # Orchestrator fields.
    sub_question: str  # per-subagent: the question this subagent researches
    sub_workspaces: Annotated[list[str], add]  # each subagent's distilled workspace

    report: str
