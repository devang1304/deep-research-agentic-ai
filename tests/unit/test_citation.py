from unittest.mock import MagicMock, patch

from deep_research.agents.citation import citation_node, strip_unknown_links
from deep_research.agents.state import SourceRef


def test_strip_unknown_links_demotes_unknown_urls_to_text():
    report = "Paris is the capital [source](https://en.wikipedia.org/wiki/Paris) and [x](https://evil.invented/page)."
    known = {"https://en.wikipedia.org/wiki/Paris"}
    out = strip_unknown_links(report, known)
    assert "[source](https://en.wikipedia.org/wiki/Paris)" in out  # kept
    assert "https://evil.invented/page" not in out  # stripped
    assert "and x." in out  # demoted to plain text


def test_strip_unknown_links_noop_when_all_known():
    report = "See [a](https://a.com) and [b](https://b.com)."
    out = strip_unknown_links(report, {"https://a.com", "https://b.com"})
    assert out == report


@patch("deep_research.agents.citation.get_llm_client")
def test_citation_node_strips_hallucinated_links_from_llm_output(mock_get_client):
    mock_client = MagicMock()
    # LLM (mis)cites an invented URL despite instructions.
    mock_client.chat.return_value = (
        "Paris [source](https://en.wikipedia.org/wiki/Paris), also [bad](https://made.up/x)."
    )
    mock_get_client.return_value = mock_client

    state = {
        "report": "Paris is the capital.",
        "sources": [
            SourceRef(id="1", title="Paris", url="https://en.wikipedia.org/wiki/Paris", snippet="")
        ],
    }
    result = citation_node(state)
    assert "https://en.wikipedia.org/wiki/Paris" in result["report"]
    assert "https://made.up/x" not in result["report"]


def test_citation_node_without_sources_returns_report():
    state = {"report": "Some text with no links.", "sources": []}
    result = citation_node(state)
    assert result["report"] == "Some text with no links."
