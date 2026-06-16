from unittest.mock import MagicMock, patch

from deep_research.agents.nodes import (
    parse_action,
    react_step_node,
    reconstruct_node,
    route_after_reconstruct,
    route_after_step,
    synthesize_workspace_node,
    tool_node,
)
from deep_research.agents.state import SourceRef, _dedup_sources
from deep_research.tools.web_search import SearchResult


def test_parse_action_valid_json():
    text = '{"thought": "look it up", "action": "search", "input": "capital of France"}'
    assert parse_action(text) == {
        "thought": "look it up",
        "action": "search",
        "input": "capital of France",
    }


def test_parse_action_extracts_json_embedded_in_prose():
    text = 'Sure! {"action": "fetch", "input": "https://example.com"} done'
    action = parse_action(text)
    assert action["action"] == "fetch"
    assert action["input"] == "https://example.com"


def test_parse_action_falls_back_to_search_on_malformed():
    action = parse_action("I think we should look up the capital of France")
    assert action["action"] == "search"
    assert "capital of France" in action["input"]


def test_parse_action_falls_back_on_invalid_action_name():
    action = parse_action('{"action": "teleport", "input": "x"}')
    assert action["action"] == "search"


@patch("deep_research.agents.nodes.get_llm_client")
def test_react_step_node_returns_parsed_action(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = '{"action": "search", "input": "France capital"}'
    mock_get_client.return_value = mock_client

    result = react_step_node({"query": "q", "workspace": "ws", "round": 0, "max_rounds": 8})

    assert result["next_action"]["action"] == "search"
    assert result["next_action"]["input"] == "France capital"


@patch("deep_research.agents.nodes.get_llm_client")
def test_react_step_overrides_premature_finish_without_evidence(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = '{"action": "finish", "input": ""}'
    mock_get_client.return_value = mock_client

    # No sources gathered yet -> finish must be overridden to a search.
    result = react_step_node({"query": "capital of France", "round": 0, "sources": []})
    assert result["next_action"]["action"] == "search"
    assert result["next_action"]["input"] == "capital of France"


@patch("deep_research.agents.nodes.get_llm_client")
def test_react_step_allows_finish_once_evidence_exists(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = '{"action": "finish", "input": ""}'
    mock_get_client.return_value = mock_client

    sources = [SourceRef(id="a", title="t", url="https://x", snippet="s")]
    result = react_step_node({"query": "q", "round": 1, "sources": sources})
    assert result["next_action"]["action"] == "finish"


def test_route_after_step_finish_goes_to_synthesize():
    assert route_after_step({"next_action": {"action": "finish"}, "round": 0, "max_rounds": 8}) == (
        "synthesize"
    )


def test_route_after_step_non_finish_always_runs_tool():
    # The round cap is enforced by route_after_reconstruct, not here: a non-finish
    # action routes to the tool regardless of round.
    assert route_after_step({"next_action": {"action": "search"}, "round": 1}) == "tool"
    assert route_after_step({"next_action": {"action": "search"}, "round": 99}) == "tool"


@patch("deep_research.agents.nodes.WebSearchClient")
def test_tool_node_search_records_sources(mock_search_cls):
    mock_client = MagicMock()
    mock_client.search.return_value = [
        SearchResult(title="Paris", url="https://en.wikipedia.org/wiki/Paris", snippet="capital"),
    ]
    mock_search_cls.return_value = mock_client

    result = tool_node({"next_action": {"action": "search", "input": "capital of France"}})

    assert "Search results" in result["last_observation"]
    assert len(result["sources"]) == 1
    assert result["sources"][0]["url"] == "https://en.wikipedia.org/wiki/Paris"


@patch("deep_research.agents.nodes.fetch_page_text")
def test_tool_node_fetch_truncates_and_records_source(mock_fetch):
    mock_fetch.return_value = "x" * 100_000
    result = tool_node({"next_action": {"action": "fetch", "input": "https://example.com"}})

    settings_limit = 6000
    assert len(result["last_observation"]) <= settings_limit + 100  # plus the small prefix
    assert result["sources"][0]["url"] == "https://example.com"


def test_tool_node_retrieve_without_corpus():
    result = tool_node({"next_action": {"action": "retrieve", "input": "x"}, "corpus": None})
    assert "no local corpus" in result["last_observation"]
    assert result["sources"] == []


@patch("deep_research.agents.nodes.get_llm_client")
def test_reconstruct_node_folds_observation_and_clears_raw(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "## Findings\n- Paris is the capital (url)"
    mock_get_client.return_value = mock_client

    state = {
        "query": "q",
        "workspace": "old",
        "last_observation": "raw page text",
        "next_action": {"action": "search", "input": "q"},
        "round": 2,
    }
    result = reconstruct_node(state)

    assert result["workspace"].startswith("## Findings")
    assert result["round"] == 3
    assert result["last_observation"] == ""  # raw observation discarded


@patch("deep_research.agents.nodes.get_llm_client")
def test_reconstruct_node_keeps_old_workspace_if_llm_empty(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "   "
    mock_get_client.return_value = mock_client

    result = reconstruct_node({"query": "q", "workspace": "keepme", "round": 0})
    assert result["workspace"] == "keepme"


def test_route_after_reconstruct_round_cap():
    assert route_after_reconstruct({"round": 8, "max_rounds": 8}) == "synthesize"
    assert route_after_reconstruct({"round": 3, "max_rounds": 8}) == "react_step"


@patch("deep_research.agents.nodes.get_llm_client")
def test_synthesize_workspace_node_builds_report(mock_get_client):
    mock_client = MagicMock()
    mock_client.chat.return_value = "# Report\nParis."
    mock_get_client.return_value = mock_client

    sources = [SourceRef(id="a", title="Paris", url="https://x", snippet="s")]
    result = synthesize_workspace_node({"query": "q", "workspace": "ws", "sources": sources})
    assert result["report"].startswith("# Report")


def test_dedup_sources_reducer_dedups_by_url():
    left = [SourceRef(id="1", title="A", url="https://a", snippet="")]
    right = [
        SourceRef(id="2", title="A again", url="https://a", snippet=""),  # dup url
        SourceRef(id="3", title="B", url="https://b", snippet=""),
    ]
    merged = _dedup_sources(left, right)
    assert [s["url"] for s in merged] == ["https://a", "https://b"]
