"""Inference — usage."""

from __future__ import annotations


def usage_record(calls):
    usages = [a.completion.usage if a.completion else None for call in calls for a in call.attempts]
    result = {"attempts": len(usages)}
    for name in ("prompt_tokens", "completion_tokens", "reasoning_tokens", "total_tokens", "cost"):
        values = [getattr(u, name) if u else None for u in usages]
        result[name] = {"reported": sum(v for v in values if v is not None), "missing": sum(v is None for v in values)}
    return result
