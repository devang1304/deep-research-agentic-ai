from deep_research.tools.web_search import (
    SearchResult,
    _domain,
    _rank_results,
    _source_score,
)


def _r(url: str, title: str = "t") -> SearchResult:
    return SearchResult(title=title, url=url, snippet="s")


def test_domain_strips_www():
    assert _domain("https://www.example.com/a/b") == "example.com"
    assert _domain("https://sub.example.org") == "sub.example.org"


def test_source_score_prefers_authoritative_demotes_farms():
    assert _source_score("https://en.wikipedia.org/wiki/Paris") == 2
    assert _source_score("https://nasa.gov/x") == 2
    assert _source_score("https://random-blog.com/x") == 1
    assert _source_score("https://www.pinterest.com/x") == -1


def test_rank_results_promotes_authoritative_sources():
    results = [
        _r("https://contentfarm.com/a"),
        _r("https://en.wikipedia.org/wiki/Paris"),
        _r("https://www.quora.com/q"),
    ]
    ranked = _rank_results(results, limit=3)
    # Wikipedia (score 2) first, quora (score -1) last.
    assert ranked[0].url == "https://en.wikipedia.org/wiki/Paris"
    assert ranked[-1].url == "https://www.quora.com/q"


def test_rank_results_caps_per_domain_and_truncates():
    results = [_r(f"https://example.com/{i}") for i in range(5)]
    ranked = _rank_results(results, limit=4)
    # At most 2 per domain.
    assert len(ranked) == 2


def test_rank_results_stable_within_same_score():
    results = [_r("https://a.com/1"), _r("https://b.com/2")]
    ranked = _rank_results(results, limit=2)
    assert [r.url for r in ranked] == ["https://a.com/1", "https://b.com/2"]
