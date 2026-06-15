"""API routes for running research and ingesting local documents."""

import json
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from deep_research.agents.graph import get_graph, run_research
from deep_research.api.schemas import (
    IngestRequest,
    IngestResponse,
    ResearchRequest,
    ResearchResponse,
    SourceRef,
)
from deep_research.ingestion.loader import ingest_directory

router = APIRouter()


@router.post("/research", response_model=ResearchResponse)
def research(request: ResearchRequest) -> ResearchResponse:
    """Run the full research graph and return the final report."""
    result = run_research(request.query, corpus=request.corpus)

    sources = [
        SourceRef(source=f["source"], url=f.get("url", ""), sub_question=f["sub_question"])
        for f in result.get("findings", [])
    ]

    return ResearchResponse(
        query=request.query,
        report=result.get("report", ""),
        plan=result.get("plan", []),
        sources=sources,
        iterations=result.get("iteration", 0),
    )


@router.post("/research/stream")
def research_stream(request: ResearchRequest) -> StreamingResponse:
    """Run the research graph, streaming node-level progress as newline-delimited JSON."""
    graph = get_graph()
    initial_state = {"query": request.query, "corpus": request.corpus}

    def event_stream():
        for step in graph.stream(initial_state):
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
