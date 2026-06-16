"""Helpers for recovering JSON objects from (often messy) LLM output."""

import json
import re
from typing import Any

_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any]:
    """Best-effort parse of the first JSON object in `text`.

    Returns an empty dict if no valid JSON object can be recovered. Used to parse
    LLM responses that should be JSON but may be wrapped in prose or code fences.
    """
    match = _JSON_OBJECT.search(text or "")
    if not match:
        return {}
    try:
        data = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return {}
    return data if isinstance(data, dict) else {}
