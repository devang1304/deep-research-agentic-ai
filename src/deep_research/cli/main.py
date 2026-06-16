"""Typer CLI for the deep research agent."""

import os
from pathlib import Path

import typer
import uvicorn

from deep_research.agents.graph import run_research
from deep_research.config import get_settings
from deep_research.ingestion.loader import ingest_directory
from deep_research.logging import configure_logging

app = typer.Typer(help="Fully local deep research agent.")


@app.command()
def run(
    query: str = typer.Argument(..., help="The research question to investigate."),
    corpus: str | None = typer.Option(
        None, "--corpus", help="Optional local document corpus to include in research."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write the markdown report to this file instead of stdout."
    ),
) -> None:
    """Run a deep research query and print (or save) the resulting report."""
    configure_logging()
    result = run_research(query, corpus=corpus)
    report = result.get("report", "")

    if output:
        output.write_text(report, encoding="utf-8")
        typer.echo(f"Report written to {output}")
    else:
        typer.echo(report)


@app.command()
def ingest(
    path: Path = typer.Argument(..., help="Directory of documents to ingest."),
    corpus: str = typer.Option(..., "--corpus", help="Name of the corpus to index into."),
) -> None:
    """Ingest a local directory of documents into a named corpus for retrieval."""
    configure_logging()
    if not path.is_dir():
        typer.echo(f"Not a directory: {path}", err=True)
        raise typer.Exit(code=1)

    chunks = ingest_directory(path, corpus)
    typer.echo(f"Indexed {chunks} chunks into corpus '{corpus}'")


@app.command(name="eval")
def evaluate(
    engine: str = typer.Option("react", help="Research engine: 'linear' or 'react'."),
    orchestrator: bool = typer.Option(
        False, help="Use the parallel orchestrator (react engine only)."
    ),
    dataset: Path | None = typer.Option(
        None, help="Path to a benchmark JSON file (defaults to the packaged benchmark)."
    ),
    limit: int | None = typer.Option(None, help="Only evaluate the first N items."),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Write the full JSON eval report to this file."
    ),
) -> None:
    """Evaluate a research engine over a benchmark using an LLM-as-judge."""
    # Set engine selection via env BEFORE settings are first read/cached.
    os.environ["AGENT_ENGINE"] = engine
    os.environ["ORCHESTRATOR"] = "true" if orchestrator else "false"
    get_settings.cache_clear()
    configure_logging()

    from deep_research.eval.run import format_summary, run_eval

    summary = run_eval(
        dataset_path=str(dataset) if dataset else None,
        limit=limit,
        output_path=str(output) if output else None,
    )
    typer.echo("\n" + format_summary(summary))


@app.command()
def serve(
    host: str | None = typer.Option(None, help="Override the configured API host."),
    port: int | None = typer.Option(None, help="Override the configured API port."),
    reload: bool = typer.Option(False, help="Enable auto-reload for development."),
) -> None:
    """Start the FastAPI server."""
    settings = get_settings()
    uvicorn.run(
        "deep_research.api.main:app",
        host=host or settings.api_host,
        port=port or settings.api_port,
        reload=reload,
    )


if __name__ == "__main__":
    app()
