"""API routes for running research and ingesting local documents."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from deep_research.agents.graph import get_engine_graph, recursion_limit_for, run_research
from deep_research.agents.state import ResearchState
from deep_research.api.schemas import (
    IngestRequest,
    IngestResponse,
    ResearchRequest,
    ResearchResponse,
    SourceRef,
)
from deep_research.config import get_settings
from deep_research.ingestion.loader import ingest_directory

router = APIRouter()


def _extract_sources(result: ResearchState) -> list[SourceRef]:
    """Build response sources from whichever state shape the engine produced.

    The react engine exposes a compact `sources` registry (id/title/url/snippet);
    the legacy linear engine exposes `findings` (source/url/sub_question).
    """
    registry = result.get("sources")
    if registry:
        return [
            SourceRef(source=s.get("title") or s.get("url", ""), url=s.get("url", ""))
            for s in registry
        ]
    return [
        SourceRef(
            source=f.get("source", ""),
            url=f.get("url", ""),
            sub_question=f.get("sub_question", ""),
        )
        for f in result.get("findings", [])
    ]


@router.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    """Run the configured research engine and return the final report."""
    result = run_research(request.query, corpus=request.corpus)

    return ResearchResponse(
        query=request.query,
        report=result.get("report", ""),
        plan=result.get("plan", []),
        sources=_extract_sources(result),
        iterations=result.get("round", result.get("iteration", 0)),
    )


@router.post("/research/stream")
def research_stream(request: ResearchRequest) -> StreamingResponse:
    """Stream node-level progress of the configured engine as newline-delimited JSON.

    Uses the same engine selection as `/research` (heavy mode is not streamable and
    falls back to the react/orchestrator graph).
    """
    graph = get_engine_graph()
    recursion_limit = recursion_limit_for(get_settings())
    initial_state = {"query": request.query, "corpus": request.corpus}

    def event_stream():
        for step in graph.stream(initial_state, config={"recursion_limit": recursion_limit}):
            for node_name, node_output in step.items():
                payload = {"node": node_name, "output": node_output}
                yield json.dumps(payload, default=str) + "\n"

    return StreamingResponse(event_stream(), media_type="application/x-ndjson")


@router.post("/ingest", response_model=IngestResponse)
def ingest(request: IngestRequest) -> IngestResponse:
    """Ingest a local directory of documents into a named corpus."""
    directory = Path(request.path).expanduser().resolve()
    if not directory.is_dir():
        raise HTTPException(status_code=400, detail=f"Not a directory: {directory}")

    chunks_indexed = ingest_directory(directory, request.corpus)
    return IngestResponse(corpus=request.corpus, chunks_indexed=chunks_indexed)
