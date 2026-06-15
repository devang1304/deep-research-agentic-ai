"""Shared state passed between LangGraph nodes during a research run."""

from operator import add
from typing import Annotated, TypedDict


class Finding(TypedDict):
    """A single piece of evidence gathered while researching a sub-question."""

    sub_question: str
    source: str
    url: str
    content: str


class ResearchState(TypedDict, total=False):
    """State threaded through the research graph.

    `findings` accumulates across iterations via the `add` reducer so each
    node only needs to return the new findings it gathered.
    """

    query: str
    corpus: str | None
    plan: list[str]
    pending_questions: list[str]
    findings: Annotated[list[Finding], add]
    iteration: int
    max_iterations: int
    should_continue: bool
    report: str
