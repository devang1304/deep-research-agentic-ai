"""LLM-as-judge scoring for research reports.

Scores the four answer-quality dimensions an LLM can judge from the final report
(end-state evaluation, per Anthropic's rubric). Tool efficiency is reported
separately as run metadata (rounds, sources) rather than guessed by the judge.
"""

from typing import Any

from deep_research.json_utils import extract_json_object
from deep_research.llm.client import get_llm_client
from deep_research.logging import get_logger

logger = get_logger(__name__)

_DIMENSIONS = ("factual_accuracy", "citation_accuracy", "completeness", "source_quality")

JUDGE_SYSTEM_PROMPT = """You are a strict evaluator of research reports. Score the report on each \
dimension from 0.0 (terrible) to 1.0 (excellent):

- factual_accuracy: are the claims correct (and consistent with the reference answer if given)?
- citation_accuracy: are claims backed by inline [source](url) citations that plausibly \
support them?
- completeness: does the report fully address the question?
- source_quality: are the cited sources authoritative/primary rather than low-quality?

Respond with ONLY a JSON object:
{"factual_accuracy": 0.0, "citation_accuracy": 0.0, "completeness": 0.0, "source_quality": 0.0, \
"justification": "<one sentence>"}"""

JUDGE_USER_TEMPLATE = """Research question: {query}
{reference_block}
Report to evaluate:
{report}

Number of distinct sources cited by the agent: {num_sources}

Score it as a single JSON object."""


def _parse_scores(text: str) -> dict[str, Any]:
    data = extract_json_object(text)

    scores: dict[str, Any] = {}
    for dim in _DIMENSIONS:
        raw = data.get(dim)
        if not isinstance(raw, (int, float, str)):
            scores[dim] = 0.0
            continue
        try:
            scores[dim] = max(0.0, min(1.0, float(raw)))
        except (TypeError, ValueError):
            scores[dim] = 0.0
    scores["justification"] = str(data.get("justification", ""))
    scores["overall"] = round(sum(scores[d] for d in _DIMENSIONS) / len(_DIMENSIONS), 3)
    return scores


def judge_report(
    query: str,
    report: str,
    reference: str | None = None,
    num_sources: int = 0,
) -> dict[str, Any]:
    """Score a report 0-1 on each rubric dimension plus an overall mean."""
    if not report.strip():
        return {**{d: 0.0 for d in _DIMENSIONS}, "overall": 0.0, "justification": "empty report"}

    reference_block = f"Reference answer (ground truth): {reference}\n" if reference else ""
    client = get_llm_client()
    response = client.chat(
        [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": JUDGE_USER_TEMPLATE.format(
                    query=query,
                    reference_block=reference_block,
                    report=report,
                    num_sources=num_sources,
                ),
            },
        ],
        temperature=0.0,
    )
    return _parse_scores(response)
