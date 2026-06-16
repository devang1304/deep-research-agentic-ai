from deep_research.json_utils import extract_json_object


def test_extracts_plain_json():
    assert extract_json_object('{"a": 1, "b": "x"}') == {"a": 1, "b": "x"}


def test_extracts_json_embedded_in_prose():
    assert extract_json_object('sure: {"a": 1} done') == {"a": 1}


def test_returns_empty_on_garbage():
    assert extract_json_object("no json here") == {}
    assert extract_json_object("") == {}


def test_returns_empty_when_top_level_is_not_object():
    # A JSON array is not a dict -> empty.
    assert extract_json_object("[1, 2, 3]") == {}
