"""Tolerant extraction of JSON from LLM output (fences, prose, trailing commas).

Small local models (qwen2.5:3b) drift from strict JSON; this module makes the
parsing resilient while keeping failure detectable.
"""

from __future__ import annotations

import json
import re
from typing import Any


class JSONParseError(ValueError):
    pass


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    return m.group(1).strip() if m else text.strip()


def _extract_balanced(text: str, opener: str, closer: str) -> Any:
    """Find the first top-level JSON object/array via a balanced-brace scan."""
    start = text.find(opener)
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_json_response(text: str) -> Any:
    """Parse an LLM reply into JSON.

    Accepts markdown code fences, prose wrapping, a BOM, and trailing commas.
    Raises JSONParseError when no valid JSON can be found.
    """
    if not text:
        raise JSONParseError("empty LLM output")
    body = _strip_fences(text)
    candidates = [
        body,
        _extract_balanced(body, "{", "}"),
        _extract_balanced(body, "[", "]"),
    ]
    for candidate in candidates:
        if not candidate:
            continue
        cleaned = re.sub(r",(\s*[}\]])", r"\1", candidate)  # drop trailing commas
        try:
            return json.loads(cleaned)
        except (ValueError, TypeError):
            continue
    raise JSONParseError(f"no JSON found in LLM output: {text[:120]!r}")
