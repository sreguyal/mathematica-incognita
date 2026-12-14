"""Compress interrupted exploration directly, preserving provider reasoning when possible."""

import json
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from equational.exploration.guides import Guide
from equational.inference.calls import call_model
from equational.inference.execution import (normal_completion, response_directory, execute_request,
                                       ExecutionSettings, RequestJob)
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind, ModelRequest, OutputBudget, BudgetUnit
from equational.inference.tokens import count_tokens
from equational.persistence import write_json
from equational.prompt_templates import render_prompt


def _conversation(outcome):
    history = list(deepcopy(outcome.request.messages or (
        {"role": "user", "content": outcome.request.prompt},)))
    completion = outcome.completion
    last = deepcopy(completion.assistant_message or {})
    last.setdefault("role", "assistant")
    if not last.get("content"):
        last["content"] = completion.content
    history.append(last)
    return history


def _has_provider_reasoning(history):
    for message in history:
        for block in message.get("reasoning_details") or ():
            if isinstance(block, dict) and (block.get("type") == "reasoning.encrypted" or block.get("signature")):
                return True
        content = message.get("content")
        if isinstance(content, list) and any(isinstance(block, dict) and
                block.get("type") in ("thinking", "redacted_thinking") for block in content):
            return True
    return False


def _readable_messages(outcome):
    """Keep chronological text/tool results; never attempt to decode opaque blocks."""
    history = _conversation(outcome)
    messages, has_progress = [], False
    for message in history:
        role = message.get("role")
        if role not in ("assistant", "tool"):
            continue
        parts = []
        for key in ("reasoning", "reasoning_content"):
            text = message.get(key)
            if isinstance(text, str) and text.strip() and text not in parts:
                parts.append(text)
        for detail in message.get("reasoning_details") or ():
            if not isinstance(detail, dict):
                continue
            if detail.get("type") in ("reasoning.text", "reasoning.summary"):
                text = detail.get("text") or detail.get("summary")
                if isinstance(text, str) and text.strip() and text not in parts:
                    parts.append(text)
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            if content not in parts:
                parts.append(content)
        elif isinstance(content, list):
            for block in content:
                if not isinstance(block, dict):
                    continue
                text = (block.get("text") if block.get("type") == "text" else
                        block.get("thinking") if block.get("type") == "thinking" else None)
                if isinstance(text, str) and text.strip() and text not in parts:
                    parts.append(text)
        if parts:
            messages.append({"role": role, "text": "\n\n".join(parts)})
            has_progress |= role == "assistant"
    return messages if has_progress else []


def recover_truncated_exploration(theory, source, outcomes, limit, client, *, root,
                                  policy=None, model=None, max_attempts=3,
                                  reasoning_context="all_turns"):
    """One trace-to-guide request, using a configurable model and generation policy.

    ``limit`` is the soft guide-length target under the policy's token encoding;
    ``policy.max_tokens`` separately bounds generation, including reasoning.
    Provider reasoning is forwarded unchanged only to the originating model.
    A different summarizer receives readable text only. Provider support for
    retained thinking varies; forwarding does not establish that it was used.
    The original exploration artifact is neither modified nor marked successful.
    """
    if source.theory != theory.text:
        raise ValueError("exploration artifact belongs to a different theory presentation")
    if type(limit) is not int or limit < 1:
        raise ValueError("guide token limit must be a positive integer")
    if (source.finish_reason != "length" or not outcomes
            or outcomes[-1].status != "truncated" or outcomes[-1].completion is None):
        raise ValueError("recovery requires an exploration truncated at its output limit")
    policy = policy or ModelPolicy(max_tokens=max(4096, 4*limit), reasoning="low")
    if reasoning_context not in (None, "all_turns", "current_turn"):
        raise ValueError("invalid reasoning context")
    model = model or source.model
    root = Path(root)
    session = f"{theory.id}-truncation-compression-{source.artifact_id}-{limit}"
    response_record = response_directory(model, session)/"audit"/"compression.json"
    provenance = {"source_artifact_id": source.artifact_id,
                  "response_record": str(response_record),
                  "recovered_from_truncation": True, "target_tokens": limit,
                  "policy": asdict(policy), "token_encoding": policy.token_encoding}
    transcript = _readable_messages(outcomes[-1])
    history = _conversation(outcomes[-1])
    has_provider_reasoning = _has_provider_reasoning(history)
    forward_reasoning = has_provider_reasoning and model == source.model == outcomes[-1].model
    provenance["provider_reasoning_forwarded"] = forward_reasoning
    if not transcript and not forward_reasoning:
        failure = "opaque_reasoning_requires_original_model" if has_provider_reasoning else "no_readable_progress"
        write_json(root/response_record, {"status": "skipped", "reason": failure,
                                         **provenance})
        return Guide(model, theory.id, 0, "", kind="compressed", status="failed",
                     source={**provenance, "failure": failure},
                     condition=f"guide-{limit}"), None
    prompt = render_prompt("exploration/prompts/truncation.md", theory=theory.text,
                           target_tokens=limit, transcript=json.dumps(transcript, ensure_ascii=False))
    if forward_reasoning:
        request = ModelRequest(RequestKind.CHEATSHEET, prompt,
            OutputBudget(policy.max_tokens, BudgetUnit.TOKENS),
            messages=(*history, {"role": "user", "content": prompt}))
        execution = policy.execution
        if execution.reasoning is not None:
            execution = replace(execution, reasoning=replace(execution.reasoning, context=reasoning_context))
        provenance["reasoning_context"] = execution.reasoning.context if execution.reasoning else None
        outcome = execute_request(RequestJob(session, model, "compression", None, request),
                                  client, execution, ExecutionSettings(max_attempts=max_attempts), root)
    else:
        outcome = call_model(client, model, policy, max_attempts, root, session,
                             "compression", prompt, RequestKind.CHEATSHEET)
    completion = outcome.completion
    notes = completion.content if completion else ""
    tokens = count_tokens(notes, policy.token_encoding)
    used = completion.usage.completion_tokens if completion else None
    good = (normal_completion(outcome) and bool(notes.strip())
            and used is not None and used <= policy.max_tokens)
    provenance["guide_tokens"] = tokens
    provenance["target_is_soft"] = True
    return Guide(model, theory.id, 0, notes, kind="compressed",
                 status="succeeded" if good else "failed", source=provenance,
                 condition=f"guide-{limit}"), outcome
