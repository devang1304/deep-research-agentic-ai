"""Benchmark dataset loading and (no-RL) synthetic question generation."""

import json
import random
from pathlib import Path
from typing import Any

from deep_research.config import get_settings
from deep_research.ingestion.vectorstore import get_collection
from deep_research.llm.client import get_llm_client
from deep_research.logging import get_logger

logger = get_logger(__name__)

DEFAULT_DATASET = Path(__file__).parent / "datasets" / "default.json"

_SYNTH_SYSTEM = (
    "You write evaluation questions for a research agent. Given an excerpt, write ONE "
    "self-contained factual question that the excerpt answers. Respond with only the question."
)


def load_dataset(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load the benchmark dataset.

    Resolution order: explicit `path` -> `settings.eval_dataset_path` -> the
    packaged default benchmark.
    """
    if path is None:
        configured = get_settings().eval_dataset_path
        path = Path(configured) if configured else DEFAULT_DATASET
    path = Path(path)
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"Dataset {path} must be a JSON list of items")
    return data


def generate_synthetic_questions(corpus: str, n: int = 5) -> list[dict[str, Any]]:
    """Generate questions from a local corpus (no RL — pure measurement/curation).

    Samples chunks from the Chroma corpus and asks the LLM to write a factual
    question each excerpt answers. Useful for expanding coverage and curating
    difficulty against documents the agent can actually retrieve.
    """
    collection = get_collection(corpus)
    count = collection.count()
    if count == 0:
        logger.warning("Corpus %r is empty; no synthetic questions generated", corpus)
        return []

    got = collection.get(include=["documents"], limit=min(count, max(n * 3, n)))
    documents = [d for d in (got.get("documents") or []) if d]
    random.shuffle(documents)

    client = get_llm_client()
    items: list[dict[str, Any]] = []
    for index, document in enumerate(documents[:n]):
        excerpt = document[:1500]
        question = client.chat(
            [
                {"role": "system", "content": _SYNTH_SYSTEM},
                {"role": "user", "content": f"Excerpt:\n{excerpt}\n\nQuestion:"},
            ],
            temperature=0.4,
        ).strip()
        if question:
            items.append(
                {
                    "id": f"synthetic-{corpus}-{index}",
                    "query": question,
                    "type": "synthetic",
                    "corpus": corpus,
                    "reference": None,
                }
            )
    logger.info("Generated %d synthetic questions from corpus %r", len(items), corpus)
    return items
