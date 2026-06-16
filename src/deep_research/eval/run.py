"""Evaluation harness: run the configured engine over a benchmark and score it."""

import json
import time
from pathlib import Path
from typing import Any

from deep_research.agents.graph import run_research
from deep_research.config import get_settings
from deep_research.eval.dataset import load_dataset
from deep_research.eval.judge import judge_report
from deep_research.logging import get_logger

logger = get_logger(__name__)

_DIMENSIONS = ("factual_accuracy", "citation_accuracy", "completeness", "source_quality", "overall")


def _aggregate(results: list[dict[str, Any]]) -> dict[str, float]:
    if not results:
        return {dim: 0.0 for dim in _DIMENSIONS}
    agg = {}
    for dim in _DIMENSIONS:
        agg[dim] = round(sum(r["scores"][dim] for r in results) / len(results), 3)
    agg["avg_rounds"] = round(sum(r["rounds"] for r in results) / len(results), 2)
    agg["avg_sources"] = round(sum(r["num_sources"] for r in results) / len(results), 2)
    return agg


def run_eval(
    dataset_path: str | None = None,
    limit: int | None = None,
    output_path: str | None = None,
) -> dict[str, Any]:
    """Run the configured research engine over the dataset and judge each report."""
    settings = get_settings()
    items = load_dataset(dataset_path)
    if limit:
        items = items[:limit]

    engine: str = settings.agent_engine
    if engine == "react" and settings.orchestrator:
        engine = "orchestrator"
    logger.info("Evaluating engine=%s over %d item(s)", engine, len(items))

    results: list[dict[str, Any]] = []
    for item in items:
        started = time.time()
        state = run_research(item["query"], corpus=item.get("corpus"))
        report = state.get("report", "")
        num_sources = len(state.get("sources", state.get("findings", [])))
        scores = judge_report(
            query=item["query"],
            report=report,
            reference=item.get("reference"),
            num_sources=num_sources,
        )
        result = {
            "id": item["id"],
            "query": item["query"],
            "type": item.get("type", "unknown"),
            "scores": scores,
            "num_sources": num_sources,
            "rounds": state.get("round", state.get("iteration", 0)),
            "elapsed_s": round(time.time() - started, 1),
        }
        results.append(result)
        logger.info(
            "[%s] overall=%.2f sources=%d rounds=%d (%.0fs)",
            item["id"],
            scores["overall"],
            num_sources,
            result["rounds"],
            result["elapsed_s"],
        )

    aggregate = _aggregate(results)
    summary = {"engine": engine, "n": len(results), "aggregate": aggregate, "results": results}

    if output_path:
        Path(output_path).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        logger.info("Wrote eval report to %s", output_path)

    return summary


def format_summary(summary: dict[str, Any]) -> str:
    """Render an eval summary as a readable text block."""
    agg = summary["aggregate"]
    lines = [
        f"Engine: {summary['engine']}   items: {summary['n']}",
        "",
        f"  factual_accuracy : {agg['factual_accuracy']:.3f}",
        f"  citation_accuracy: {agg['citation_accuracy']:.3f}",
        f"  completeness     : {agg['completeness']:.3f}",
        f"  source_quality   : {agg['source_quality']:.3f}",
        f"  OVERALL          : {agg['overall']:.3f}",
        "",
        f"  avg rounds: {agg['avg_rounds']}   avg sources: {agg['avg_sources']}",
    ]
    return "\n".join(lines)
