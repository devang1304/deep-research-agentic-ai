from unittest.mock import MagicMock, patch

from deep_research.agents.orchestrator import (
    fan_out_subagents,
    lead_synthesize_node,
    orchestrator_plan_node,
    subagent_node,
)
from deep_research.agents.state import SourceRef


@patch("deep_research.agents.orchestrator.get_settings")
@patch("deep_research.agents.orchestrator.get_llm_client")
def test_orchestrator_plan_caps_at_max_subagents(mock_get_client, mock_get_settings):
    mock_get_settings.return_value = MagicMock(max_subagents=2)
    mock_client = MagicMock()
    mock_client.chat.return_value = "1. A\n2. B\n3. C\n4. D"
    mock_get_client.return_value = mock_client

    result = orchestrator_plan_node({"query": "q"})
    assert result["plan"] == ["A", "B"]  # capped at 2


@patch("deep_research.agents.orchestrator.get_settings")
@patch("deep_research.agents.orchestrator.get_llm_client")
def test_orchestrator_plan_falls_back_to_query(mock_get_client, mock_get_settings):
    mock_get_settings.return_value = MagicMock(max_subagents=3)
    mock_client = MagicMock()
    mock_client.chat.return_value = ""
    mock_get_client.return_value = mock_client

    result = orchestrator_plan_node({"query": "only question"})
    assert result["plan"] == ["only question"]


def test_fan_out_subagents_emits_one_send_per_subquestion():
    state = {"query": "main", "corpus": "docs", "plan": ["sub1", "sub2"]}
    sends = fan_out_subagents(state)

    assert [s.node for s in sends] == ["subagent", "subagent"]
    assert [s.arg["sub_question"] for s in sends] == ["sub1", "sub2"]
    assert all(s.arg["corpus"] == "docs" for s in sends)
    assert all(s.arg["query"] == "main" for s in sends)


@patch("deep_research.agents.graph.get_researcher_graph")
def test_subagent_node_returns_workspace_and_sources(mock_get_researcher):
    mock_graph = MagicMock()
    mock_graph.invoke.return_value = {
        "workspace": "## Findings\n- fact (url)",
        "sources": [SourceRef(id="1", title="t", url="https://x", snippet="s")],
    }
    mock_get_researcher.return_value = mock_graph

    result = subagent_node({"sub_question": "sub1", "query": "main", "corpus": None})

    assert len(result["sub_workspaces"]) == 1
    assert "Sub-question: sub1" in result["sub_workspaces"][0]
    assert result["sources"][0]["url"] == "https://x"


@patch("deep_research.agents.nodes.get_llm_client")
def test_lead_synthesize_combines_workspaces(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "# Combined report"
    mock_get_client.return_value = mock_client

    state = {
        "query": "main",
        "sub_workspaces": ["### Sub-question: a\nws-a", "### Sub-question: b\nws-b"],
        "sources": [],
    }
    result = lead_synthesize_node(state)
    assert result["report"] == "# Combined report"
    # Both workspaces should have been passed to the LLM.
    user_msg = mock_client.chat.call_args[0][0][1]["content"]
    assert "ws-a" in user_msg and "ws-b" in user_msg
