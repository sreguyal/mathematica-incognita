"""Render an equational conversation or request audit as readable Markdown."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


def _markdown_math(text: str) -> str:
    """Use the Markdown renderer's supported single-dollar math delimiters."""

    def display(match: re.Match[str]) -> str:
        body = re.sub(r"\s*\n\s*", " ", match.group(1).strip())
        return f"${body}$"

    text = re.sub(r"\\\[(.*?)\\\]", display, text, flags=re.DOTALL)
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda match: f"${match.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )
    return text.replace("$$", "$")


def _json_value(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)


def _decode_json(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def _indented(text: str) -> str:
    return "\n".join(f"   {line}" if line else "" for line in text.splitlines())


def _item(number: int, label: str, body: str | None = None) -> str:
    rendered = f"{number}. **{label}**"
    if body:
        rendered += f"\n\n{_indented(body)}"
    return rendered


def render(data: dict[str, Any], source: Path) -> str:
    messages = data.get("messages")
    checks = data.get("checks", [])
    if not isinstance(messages, list) or not isinstance(checks, list):
        raise ValueError("expected top-level messages and checks lists")

    checks_by_id = {
        check["tool_call"]["id"]: check
        for check in checks
        if isinstance(check, dict)
        and isinstance(check.get("tool_call"), dict)
        and isinstance(check["tool_call"].get("id"), str)
    }
    tool_messages = {
        message.get("tool_call_id"): _decode_json(message.get("content"))
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == "tool"
        and isinstance(message.get("tool_call_id"), str)
    }

    header = [
        "# Conversation",
        "",
        f"- Source: `{source.resolve()}`",
        f"- Theory ID: `{data.get('theory_id')}`",
        f"- Model: `{data.get('model')}`",
        f"- Repetition: {data.get('repetition')}",
        f"- Status: `{data.get('status')}`",
        f"- Checker calls: {data.get('checks_used')} of {data.get('checker_quota')}",
    ]
    if data.get("error") is not None:
        header.append(f"- Error: `{data['error']}`")
    header.extend(["", "## Timeline", ""])

    events: list[tuple[str, str | None]] = []
    consumed_tool_results: set[str] = set()

    for message in messages:
        if not isinstance(message, dict):
            events.append(("Malformed message", _json_value(message)))
            continue
        role = message.get("role", "unknown")
        content = message.get("content")

        if role == "assistant":
            details = message.get("reasoning_details") or []
            has_summary = False
            for detail in details:
                if not isinstance(detail, dict):
                    events.append(("Reasoning detail", _json_value(detail)))
                    continue
                detail_type = detail.get("type", "unknown")
                index = detail.get("index")
                suffix = f" (index {index})" if index is not None else ""
                if detail_type == "reasoning.summary":
                    has_summary = True
                    summary = detail.get("summary") or detail.get("text") or ""
                    events.append((f"Reasoning summary{suffix}", _markdown_math(str(summary))))
                elif detail_type == "reasoning.encrypted":
                    payload = detail.get("data", "")
                    description = (
                        f"Opaque payload omitted ({len(payload)} characters)"
                        if isinstance(payload, str)
                        else "Opaque payload omitted"
                    )
                    if detail.get("format"):
                        description += f"; format `{detail['format']}`"
                    events.append((f"Encrypted reasoning{suffix}", description + "."))
                elif detail_type == "reasoning.text":
                    events.append((f"Reasoning{suffix}", _markdown_math(str(detail.get("text", "")))))
                else:
                    events.append((f"Reasoning detail: `{detail_type}`{suffix}", _json_value(detail)))

            reasoning = message.get("reasoning")
            if reasoning and not has_summary:
                events.append(("Reasoning", _markdown_math(str(reasoning))))

            for call in message.get("tool_calls") or []:
                if not isinstance(call, dict):
                    events.append(("Malformed tool call", _json_value(call)))
                    continue
                function = call.get("function") or {}
                call_id = call.get("id")
                name = function.get("name", "unknown")
                arguments = _decode_json(function.get("arguments"))
                check = checks_by_id.get(call_id, {})
                response = tool_messages.get(call_id)
                audit = check.get("result")
                status = response.get("status") if isinstance(response, dict) else None
                body = [f"Call ID: `{call_id}`"]
                if isinstance(response, str):
                    body.append(f"Tool response: `{response}`")
                if status is not None:
                    body.append(f"Status: `{status}`")
                if isinstance(check.get("elapsed_seconds"), (int, float)):
                    body.append(f"Elapsed: {check['elapsed_seconds']:.3f} seconds")
                body.extend(["", "Supplied arguments:", "", "```json", _json_value(arguments), "```"])
                if response is not None and not isinstance(response, str):
                    body.extend([
                        "", "<details>", "<summary>Tool response JSON</summary>", "",
                        "```json", _json_value(response), "```", "", "</details>",
                    ])
                elif response is None:
                    body.extend(["", "_No matching tool response was recorded._"])
                if audit is not None:
                    body.extend([
                        "", "<details>", "<summary>Private checker audit (not a model-facing message)</summary>", "",
                        "```json", _json_value(audit), "```", "", "</details>",
                    ])
                events.append((f"Tool call: `{name}`", "\n".join(body)))
                if isinstance(call_id, str):
                    consumed_tool_results.add(call_id)

            if isinstance(content, str) and content.strip():
                events.append(("Assistant response", _markdown_math(content.strip())))
        elif role == "tool":
            call_id = message.get("tool_call_id")
            if call_id not in consumed_tool_results:
                body = f"Call ID: `{call_id}`\n\n```json\n{_json_value(_decode_json(content))}\n```"
                events.append(("Unmatched tool response", body))
        elif isinstance(content, str):
            events.append((f"{str(role).capitalize()} message", _markdown_math(content.strip())))
        else:
            events.append((f"{str(role).capitalize()} message", _json_value(content)))

    rendered_events = [
        _item(number, label, body)
        for number, (label, body) in enumerate(events, start=1)
    ]
    return "\n".join(header + ["\n\n".join(rendered_events), ""])


def render_request(data: dict[str, Any], source: Path) -> str:
    """Render a saved model request, including compression, as a timeline."""
    request = data.get("request")
    attempts = data.get("attempts")
    if not isinstance(request, dict) or not isinstance(attempts, (list, tuple)):
        raise ValueError("expected top-level request object and attempts list")

    header = [
        f"# {str(data.get('stage', 'Model request')).replace('_', ' ').title()}",
        "",
        f"- Source: `{source.resolve()}`",
        f"- Session: `{data.get('session_id')}`",
        f"- Model: `{data.get('model')}`",
        f"- Status: `{data.get('status')}`",
    ]
    if data.get("error") is not None:
        header.append(f"- Error: `{data['error']}`")
    header.extend(["", "## Timeline", ""])

    budget = request.get("output_budget") or {}
    request_body = [f"Kind: `{request.get('kind')}`"]
    if budget:
        request_body.append(f"Output budget: {budget.get('limit')} {budget.get('unit')}")
    request_body.extend(["", _markdown_math(str(request.get("prompt", "")))])
    events: list[tuple[str, str | None]] = [("Model request", "\n".join(request_body))]

    for number, attempt in enumerate(attempts, start=1):
        if not isinstance(attempt, dict):
            events.append((f"Malformed attempt {number}", _json_value(attempt)))
            continue
        details = [f"Started: `{attempt.get('started_at')}`"]
        if isinstance(attempt.get("elapsed_seconds"), (int, float)):
            details.append(f"Elapsed: {attempt['elapsed_seconds']:.3f} seconds")
        if attempt.get("status_code") is not None:
            details.append(f"HTTP status: `{attempt['status_code']}`")
        if attempt.get("error") is not None:
            details.append(f"Error: `{attempt['error']}`")
        completion = attempt.get("completion")
        if isinstance(completion, dict):
            details.append(f"Finish reason: `{completion.get('finish_reason')}`")
            if completion.get("usage") is not None:
                details.extend(["", "Usage:", "", "```json", _json_value(completion["usage"]), "```"])
        events.append((f"Attempt {number}", "\n".join(details)))

        if not isinstance(completion, dict):
            continue
        assistant = completion.get("assistant_message") or {}
        reasoning_details = assistant.get("reasoning_details") or [] if isinstance(assistant, dict) else []
        has_summary = False
        for detail in reasoning_details:
            if not isinstance(detail, dict):
                events.append(("Reasoning detail", _json_value(detail)))
                continue
            detail_type = detail.get("type", "unknown")
            index = detail.get("index")
            suffix = f" (index {index})" if index is not None else ""
            if detail_type == "reasoning.summary":
                has_summary = True
                events.append((f"Reasoning summary{suffix}", _markdown_math(str(
                    detail.get("summary") or detail.get("text") or ""))))
            elif detail_type == "reasoning.encrypted":
                payload = detail.get("data", "")
                size = f" ({len(payload)} characters)" if isinstance(payload, str) else ""
                events.append((f"Encrypted reasoning{suffix}", f"Opaque payload omitted{size}."))
            elif detail_type == "reasoning.text":
                events.append((f"Reasoning{suffix}", _markdown_math(str(detail.get("text", "")))))
            else:
                events.append((f"Reasoning detail: `{detail_type}`{suffix}", _json_value(detail)))
        if isinstance(assistant, dict) and assistant.get("reasoning") and not has_summary:
            events.append(("Reasoning", _markdown_math(str(assistant["reasoning"]))))
        content = completion.get("content")
        if isinstance(content, str) and content.strip():
            events.append((f"Model response (attempt {number})", _markdown_math(content.strip())))

    rendered_events = [_item(number, label, body)
                       for number, (label, body) in enumerate(events, start=1)]
    return "\n".join(header + ["\n\n".join(rendered_events), ""])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="source conversation or request-audit JSON")
    parser.add_argument("-o", "--output", type=Path, help="output path (default: session directory, outside audit/)")
    args = parser.parse_args()

    data = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("transcript JSON must be an object")
    if isinstance(data.get("messages"), list):
        markdown = render(data, args.input)
        name = "conversation.md"
    elif isinstance(data.get("request"), dict):
        markdown = render_request(data, args.input)
        name = f"{data.get('stage', args.input.stem)}.md"
    else:
        raise ValueError("JSON is neither a conversation nor a model request audit")
    default = args.input.parent.parent/name if args.input.parent.name == "audit" else args.input.with_suffix(".md")
    output = args.output or default
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
