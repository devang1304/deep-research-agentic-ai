from unittest.mock import MagicMock, patch

from deep_research.agents.heavy import run_heavy
from deep_research.agents.state import SourceRef


@patch("deep_research.agents.heavy.get_settings")
@patch("deep_research.agents.graph.get_researcher_graph")
@patch("deep_research.agents.nodes.get_llm_client")
def test_run_heavy_runs_k_rollouts_and_merges(mock_get_client, mock_get_researcher, mock_settings):
    mock_settings.return_value = MagicMock(
        heavy_rollouts=3, max_rounds=2, synthesis_max_tokens=1024, citation_pass=False
    )

    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "workspace": "## Findings\n- f (https://a)",
        "sources": [SourceRef(id="1", title="A", url="https://a", snippet="")],
    }
    mock_get_researcher.return_value = mock_graph

    mock_client = MagicMock()
    mock_client.chat.return_value = "# Consolidated report"
    mock_get_client.return_value = mock_client

    result = run_heavy("q", corpus=None)

    assert mock_graph.invoke.call_count == 3  # three rollouts
    assert result["report"] == "# Consolidated report"
    # Same source across rollouts should be de-duplicated.
    assert len(result["sources"]) == 1
