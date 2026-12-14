"""Deterministic guide-length limits, preferring sentence and Markdown boundaries."""

from dataclasses import replace
import re

from equational.inference.tokens import encoding


TOKEN_ENCODING = "o200k_base"
_PROTECTED = re.compile(
    r"(?P<fence>^[ \t]{0,3}(?P<marker>`{3,}|~{3,})[^\n]*(?:\n|\Z)"
    r".*?(?:^[ \t]{0,3}(?P=marker)[ \t]*(?=\n|\Z)|\Z))"
    r"|(?P<code>(?P<ticks>`+).*?(?:(?P=ticks)|\Z))"
    r"|(?P<display>\\\[.*?(?:\\\]|\Z)|(?<!\\)\$\$.*?(?:(?<!\\)\$\$|\Z))"
    r"|(?P<inline>\\\(.*?(?:\\\)|\Z)|(?<![\\$])\$(?!\$).*?(?:(?<!\\)\$(?!\$)|\Z))",
    re.MULTILINE | re.DOTALL,
)
_SENTENCE = re.compile(r"[.!?][\"'”’)}\]*_]*(?=\s|$)")
_BLOCK_START = re.compile(r"(?:#{1,6}\s|(?:[-+*]|\d+[.)])\s|`{3,}|~{3,})")
_ABBREVIATIONS = {"e.g", "i.e", "etc", "vs", "cf", "fig", "eq", "no", "dr", "mr", "mrs"}


def _usable_end(text, end):
    """Reject headings, introductions, and empty list items at the cutoff."""
    line = text[:end].rsplit("\n", 1)[-1].strip()
    return bool(line) and not (
        line.endswith(":")
        or re.match(r"#{1,6}(?:\s|$)", line)
        or re.fullmatch(r"(?:[-+*]|\d+[.)])", line)
        or re.fullmatch(r"(?:\*\*.+\*\*|__.+__|={3,}|-{3,})", line)
    )


def _boundaries(text):
    # Positions inside math/code are not cut points, even when they contain
    # punctuation or blank lines. Unclosed blocks stay protected through EOF.
    outside = bytearray(b"\1") * (len(text) + 1)
    candidates = set()
    for match in _PROTECTED.finditer(text):
        part = match.group()
        if match.group("fence") is not None:
            lines = part.splitlines()
            closed = len(lines) > 1 and lines[-1].strip() == match.group("marker")
            block = True
        elif match.group("code") is not None:
            ticks = match.group("ticks")
            closed = len(part) >= 2 * len(ticks) and part.endswith(ticks)
            block = False
        else:
            opening = next(x for x in (r"\[", r"\(", "$$", "$") if part.startswith(x))
            closing = {r"\[": r"\]", r"\(": r"\)", "$$": "$$", "$": "$"}[opening]
            closed = len(part) >= len(opening) + len(closing) and part.endswith(closing)
            block = match.group("display") is not None
        start, end = match.span()
        outside[start + 1:end] = b"\0" * (end - start - 1)
        if not closed:
            outside[end] = 0
        elif block:
            candidates.add(end)

    for match in _SENTENCE.finditer(text):
        start, end = match.span()
        if not outside[start] or not outside[end]:
            continue
        if text[start] == ".":
            word = re.search(r"[\w.]+$", text[:start])
            if word and (word.group().lower() in _ABBREVIATIONS
                         or (len(word.group()) == 1 and word.group().isupper())):
                continue
            if start and text[start - 1] == ".":
                continue
        if _usable_end(text, end):
            candidates.add(end)

    lines = list(re.finditer(r"[^\n]+(?:\n|$)|\n", text))
    for index, line in enumerate(lines):
        end = line.start() + len(line.group().rstrip())
        following = lines[index + 1].group().strip() if index + 1 < len(lines) else ""
        if (outside[end] and (not following or _BLOCK_START.match(following))
                and _usable_end(text, end)):
            candidates.add(end)
    return candidates


def cutoff_guide(guide, max_tokens=700):
    """Cap a prepared guide; retain its original text and delivery counts in source.

    Boundary detection is a conservative heuristic, not a mathematical parser.
    If no complete unit fits, use a Unicode-safe token prefix and mark the hard
    fallback. The original exploration artifact and model response are untouched.
    """
    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("guide maximum must be a positive integer")
    if not guide.reusable:
        return guide
    codec = encoding(TOKEN_ENCODING)
    tokens = codec.encode(guide.notes, disallowed_special=())
    previous = guide.source.get("cutoff", {})
    if (previous.get("max_tokens") == max_tokens
            and previous.get("token_encoding") == TOKEN_ENCODING
            and previous.get("delivered_tokens") == len(tokens) <= max_tokens):
        return guide

    notes, method = guide.notes, "unchanged"
    if len(tokens) > max_tokens:
        # A token can end partway through a UTF-8 character. Never introduce a
        # replacement character or exceed the cap when re-encoding the prefix.
        length = max_tokens
        while True:
            prefix = codec.decode_bytes(tokens[:length]).decode("utf-8", errors="ignore").rstrip()
            if len(codec.encode(prefix, disallowed_special=())) <= max_tokens:
                break
            length -= 1
        notes, method = prefix, "hard"
        for end in sorted(_boundaries(guide.notes), reverse=True):
            if end > len(prefix):
                continue
            candidate = guide.notes[:end].rstrip()
            if candidate and len(codec.encode(candidate, disallowed_special=())) <= max_tokens:
                notes, method = candidate, "boundary"
                break

    delivered = len(codec.encode(notes, disallowed_special=()))
    cutoff = {"max_tokens": max_tokens, "token_encoding": TOKEN_ENCODING,
              "original_tokens": len(tokens), "delivered_tokens": delivered,
              "truncated": notes != guide.notes, "method": method,
              "original_guide_id": guide.id}
    if cutoff["truncated"]:
        cutoff["original_notes"] = guide.notes
    return replace(guide, notes=notes,
                   source={**guide.source, "guide_tokens": delivered, "cutoff": cutoff})
