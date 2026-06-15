from unittest.mock import MagicMock, patch

from deep_research.agents.nodes import (
    _parse_numbered_list,
    plan_node,
    reflect_node,
    route_after_reflect,
)


def test_parse_numbered_list_handles_various_formats():
    text = "1. First question?\n2) Second question?\n- Third question?\n* Fourth question?"
    assert _parse_numbered_list(text) == [
        "First question?",
        "Second question?",
        "Third question?",
        "Fourth question?",
    ]


def test_parse_numbered_list_ignores_blank_lines():
    text = "1. First\n\n2. Second\n"
    assert _parse_numbered_list(text) == ["First", "Second"]


@patch("deep_research.agents.nodes.get_llm_client")
def test_plan_node_returns_subquestions(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "1. Sub A\n2. Sub B"
    mock_get_client.return_value = mock_client

    result = plan_node({"query": "Original question"})

    assert result["plan"] == ["Sub A", "Sub B"]
    assert result["pending_questions"] == ["Sub A", "Sub B"]
    assert result["iteration"] == 0
    assert result["findings"] == []


@patch("deep_research.agents.nodes.get_llm_client")
def test_plan_node_falls_back_to_query_if_empty_response(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = ""
    mock_get_client.return_value = mock_client

    result = plan_node({"query": "Original question"})

    assert result["plan"] == ["Original question"]


def test_reflect_node_stops_when_no_pending_questions():
    state = {"pending_questions": [], "iteration": 1, "max_iterations": 3}
    result = reflect_node(state)
    assert result == {"should_continue": False}


def test_reflect_node_stops_at_max_iterations():
    state = {"pending_questions": ["q"], "iteration": 3, "max_iterations": 3}
    result = reflect_node(state)
    assert result == {"should_continue": False}


@patch("deep_research.agents.nodes.get_llm_client")
def test_reflect_node_continues_when_llm_says_continue(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "CONTINUE"
    mock_get_client.return_value = mock_client

    state = {
        "query": "q",
        "pending_questions": ["q2"],
        "iteration": 1,
        "max_iterations": 3,
        "findings": [],
    }
    result = reflect_node(state)
    assert result == {"should_continue": True}


def test_route_after_reflect():
    assert route_after_reflect({"should_continue": True, "pending_questions": ["q"]}) == "research"
    assert (
        route_after_reflect({"should_continue": False, "pending_questions": ["q"]}) == "synthesize"
    )
    assert route_after_reflect({"should_continue": True, "pending_questions": []}) == "synthesize"
