"""End-to-end research run against a live vllm-metal server and SearXNG instance.

Run with: pytest -m integration
Requires:
  - vllm-metal serving at VLLM_BASE_URL (see scripts/dev_serve_llm.sh)
  - SearXNG running at SEARXNG_URL (see docker/searxng)
"""

import pytest

from deep_research.agents.graph import run_research

pytestmark = pytest.mark.integration


def test_run_research_produces_report():
    result = run_research("What is the capital of France?")
    assert result["report"]
    assert "Paris" in result["report"]
