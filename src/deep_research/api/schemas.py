"""Pydantic request/response models for the API."""

from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """Request body for starting a research run."""

    query: str = Field(..., min_length=1, description="The research question to investigate.")
    corpus: str | None = Field(
        default=None, description="Optional local document corpus to include in research."
    )


class SourceRef(BaseModel):
    """A single source used in the research findings.

    `sub_question` is populated by the legacy linear engine; the react engine's
    source registry does not track it, so it defaults to an empty string.
    """

    source: str
    url: str = ""
    sub_question: str = ""


class ResearchResponse(BaseModel):
    """Response body for a completed research run."""

    query: str
    report: str
    plan: list[str]
    sources: list[SourceRef]
    iterations: int


class IngestRequest(BaseModel):
    """Request body for ingesting local documents into a corpus."""

    path: str = Field(..., description="Filesystem path to a directory of documents.")
    corpus: str = Field(..., min_length=1, description="Name of the corpus to index into.")


class IngestResponse(BaseModel):
    """Response body after ingesting documents."""

    corpus: str
    chunks_indexed: int
