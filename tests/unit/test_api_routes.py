from deep_research.api.routes import _extract_sources


def test_extract_sources_from_react_registry():
    result = {
        "sources": [
            {"id": "1", "title": "Paris", "url": "https://en.wikipedia.org/wiki/Paris"},
            {"id": "2", "title": "", "url": "https://britannica.com/x"},
        ]
    }
    sources = _extract_sources(result)
    assert [s.source for s in sources] == ["Paris", "https://britannica.com/x"]
    assert sources[0].url == "https://en.wikipedia.org/wiki/Paris"


def test_extract_sources_from_linear_findings():
    result = {
        "findings": [
            {"source": "Doc A", "url": "https://a", "sub_question": "q1"},
            {"source": "Doc B", "url": "", "sub_question": "q2"},
        ]
    }
    sources = _extract_sources(result)
    assert [s.source for s in sources] == ["Doc A", "Doc B"]
    assert sources[0].sub_question == "q1"


def test_extract_sources_prefers_registry_over_findings():
    result = {
        "sources": [{"id": "1", "title": "T", "url": "https://x", "snippet": ""}],
        "findings": [{"source": "ignored", "url": "", "sub_question": ""}],
    }
    sources = _extract_sources(result)
    assert len(sources) == 1
    assert sources[0].source == "T"


def test_extract_sources_empty():
    assert _extract_sources({}) == []
