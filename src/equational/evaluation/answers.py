"""Evaluation — answers."""

from __future__ import annotations

import re

from equational.inference.json_response import json_response


def prediction(text):
    """Read the first answer value; subsequent fields or prose cannot revise it."""
    match = re.match(r'\s*(?:```(?:json)?\s*\n\s*)?\{\s*"answer"\s*:\s*"(follows|does_not_follow)"', text)
    if match is None:
        raise ValueError('response must start with a JSON object whose first field is answer: follows or does_not_follow')
    return match.group(1)


def strict_prediction(text):
    """Original whole-response parser, retained for format diagnostics."""
    value = json_response(text)
    if (not isinstance(value, dict) or set(value) != {"answer"}
            or value["answer"] not in ("follows", "does_not_follow")):
        raise ValueError("answer must be follows or does_not_follow, with no other fields")
    return value["answer"]


def strict_format_valid(text):
    try:
        strict_prediction(text)
        return True
    except ValueError:
        return False
