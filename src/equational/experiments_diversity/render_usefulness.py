"""Render masked checker packets and usefulness judgments as a Markdown casebook."""

import argparse
import json
import re
from pathlib import Path


LABELS = (
    "advance", "useful check", "tentative probe", "redundant",
    "misformulated", "insufficient context",
)
RATIONALE = ("current_explanation", "current_reasoning", "preceding_explanation", "preceding_reasoning")
PROSE = ("interpretation", "motivation", "consequences", "justification")


def text_block(value):
    """Keep arbitrary quoted Markdown, including code fences, inside a literal block."""
    longest = max((len(run) for run in re.findall(r"`+", value)), default=0)
    fence = "`" * max(3, longest + 1)
    return f"{fence}text\n{value}\n{fence}"


def validate_review(review, packet):
    if set(review) != {"case_id", "label", *PROSE, "quote", "prior_positions"}:
        raise ValueError("judgment fields differ from the prompt contract")
    if review["label"] not in LABELS:
        raise ValueError(f"unknown label {review['label']!r}")
    for field in PROSE:
        if not isinstance(review[field], str) or not review[field].strip():
            raise ValueError(f"{field} must contain text")
    quote = review["quote"]
    if quote is not None and (
        not isinstance(quote, str) or not quote.strip()
        or not any(quote in (packet.get(field) or "") for field in RATIONALE)
    ):
        raise ValueError("quote must be verbatim rationale from this packet or null")
    positions = review["prior_positions"]
    available = {call["position"] for call in packet["prior_calls"]}
    if not isinstance(positions, list) or any(type(p) is not int or p not in available for p in positions):
        raise ValueError("prior_positions must list call positions visible in this packet")
    if len(positions) != len(set(positions)):
        raise ValueError("duplicate cited call position")


def describe_call(call):
    rows = [f"Call {call['position']}  {call['action']}", call["conclusion"] or "(no parsed conclusion)"]
    rows.extend(f"Assume {law}" for law in call["assumptions"])
    if call["table"] is not None:
        rows.append("Submitted table  " + json.dumps(call["table"]))
    if "result" in call:
        rows.append(f"Checker result  {call['result']}")
    return "\n".join(rows)


def render_case(packet, review):
    prior = packet["prior_calls"]
    parts = [
        f"## {packet['case_id']}", f"**Judge’s label: {review['label']}**", review["justification"],
        "**Theory and submitted query**",
        text_block(packet["theory"] + "\n\n" + describe_call(packet)),
    ]
    for field in ("interpretation", "motivation", "consequences"):
        parts.extend([f"**{field.capitalize()}**", review[field]])
    if review["quote"] is not None:
        parts.extend(["**Explorer passage cited by judge**", text_block(review["quote"])])
    cited = set(review["prior_positions"])
    if cited:
        parts.extend(["**Prior calls cited by judge**",
                      text_block("\n\n".join(describe_call(q) for q in prior if q["position"] in cited))])
    parts.extend(["<details><summary>Visible checker feedback and explorer rationale</summary>",
                  text_block("\n\n".join(map(describe_call, prior)) or "No prior checker feedback.")])
    for field in RATIONALE:
        if packet.get(field):
            parts.extend([f"**{field.replace('_', ' ').capitalize()}**", text_block(packet[field])])
    if not any(packet.get(field) for field in RATIONALE):
        parts.append("No explorer rationale recorded.")
    parts.extend(["</details>", "**Reviewer’s verdict and correction, if any**  __________"])
    return "\n\n".join(parts)


def render(packets, reviews):
    if not isinstance(packets, list):
        raise ValueError("expected a JSON array of packets")
    by_id = {p["case_id"]: p for p in packets}
    if len(by_id) != len(packets):
        raise ValueError("duplicate packet case ID")
    if isinstance(reviews, dict):
        reviews = [reviews]
    if not isinstance(reviews, list) or not reviews:
        raise ValueError("expected a judgment object or a nonempty array of judgments")
    seen = set()
    cases = []
    for review in reviews:
        case_id = review["case_id"]
        if case_id not in by_id or case_id in seen:
            raise ValueError(f"unmatched or duplicate judgment ID {case_id!r}")
        packet = by_id[case_id]
        try:
            validate_review(review, packet)
        except ValueError as error:
            raise ValueError(f"{case_id}: {error}") from error
        seen.add(case_id)
        cases.append(render_case(packet, review))
    intro = (f"# Query usefulness review\n\nCases judged: {len(cases)} of {len(packets)} supplied packets."
             "\n\nAvailable labels are " + ", ".join(LABELS) + ".")
    return "\n\n".join([intro, *cases]) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("packets", type=Path, help="masked packet JSON array")
    parser.add_argument("judgments", type=Path, help="judge response object or array of responses")
    parser.add_argument("output", type=Path, help="destination Markdown file")
    args = parser.parse_args()
    try:
        packets = json.loads(args.packets.read_text(encoding="utf-8"))
        reviews = json.loads(args.judgments.read_text(encoding="utf-8"))
        markdown = render(packets, reviews)
        if args.output.resolve() in {args.packets.resolve(), args.judgments.resolve()}:
            raise ValueError("output must differ from both input files")
        args.output.write_text(markdown, encoding="utf-8")
    except (ValueError, TypeError, KeyError, OSError) as error:
        parser.exit(1, f"Cannot render casebook: {error}\n")


if __name__ == "__main__":
    main()
