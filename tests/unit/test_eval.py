from deep_research.eval.dataset import DEFAULT_DATASET, load_dataset
from deep_research.eval.judge import _parse_scores
from deep_research.eval.run import _aggregate, format_summary


def test_default_dataset_loads_and_is_well_formed():
    items = load_dataset(DEFAULT_DATASET)
    assert len(items) >= 3
    for item in items:
        assert "id" in item and "query" in item


def test_parse_scores_clamps_and_computes_overall():
    text = (
        '{"factual_accuracy": 1.5, "citation_accuracy": -2, '
        '"completeness": 0.5, "source_quality": 0.5}'
    )
    scores = _parse_scores(text)
    assert scores["factual_accuracy"] == 1.0  # clamped to 1
    assert scores["citation_accuracy"] == 0.0  # clamped to 0
    assert scores["overall"] == round((1.0 + 0.0 + 0.5 + 0.5) / 4, 3)


def test_parse_scores_handles_garbage():
    scores = _parse_scores("the model rambled with no json")
    assert scores["overall"] == 0.0
    assert all(scores[d] == 0.0 for d in ("factual_accuracy", "completeness"))


def test_aggregate_averages_dimensions():
    results = [
        {"scores": {k: 1.0 for k in _SCORE_KEYS}, "rounds": 2, "num_sources": 3},
        {"scores": {k: 0.0 for k in _SCORE_KEYS}, "rounds": 4, "num_sources": 5},
    ]
    agg = _aggregate(results)
    assert agg["overall"] == 0.5
    assert agg["avg_rounds"] == 3.0
    assert agg["avg_sources"] == 4.0


def test_format_summary_renders():
    summary = {
        "engine": "react",
        "n": 1,
        "aggregate": {
            "factual_accuracy": 0.8,
            "citation_accuracy": 0.9,
            "completeness": 0.7,
            "source_quality": 1.0,
            "overall": 0.85,
            "avg_rounds": 2.0,
            "avg_sources": 3.0,
        },
    }
    out = format_summary(summary)
    assert "OVERALL" in out and "0.850" in out


_SCORE_KEYS = (
    "factual_accuracy",
    "citation_accuracy",
    "completeness",
    "source_quality",
    "overall",
)
