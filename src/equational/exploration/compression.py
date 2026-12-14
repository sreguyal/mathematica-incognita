"""Compress a saved guide without question-bank access."""

from equational.prompt_templates import render_prompt

from pathlib import Path

from equational.exploration.guides import Guide
from equational.inference.calls import call_model
from equational.inference.execution import normal_completion, response_directory
from equational.inference.policy import ModelPolicy
from equational.inference.records import RequestKind
from equational.inference.tokens import count_tokens
from equational.persistence import write_json


def compress_guide(theory, source, limit, client, *, root, max_attempts=3, policy=None):
    """Reuse notes that fit; otherwise compress. The outcome is None when bypassed."""
    source.validate_for(theory.text)
    root = Path(root)
    if type(limit) is not int or limit < 1:
        raise ValueError("compression target must be a positive integer")
    session = f"{theory.id}-compression-{source.artifact_id}-{limit}"
    response_record = response_directory(source.model, session)/"audit"/"compression.json"
    provenance = {"source_artifact_id": source.artifact_id, "response_record": str(response_record),
                  "target_tokens": limit, "token_encoding": "o200k_base", "target_is_soft": True}
    source_tokens = count_tokens(source.notes)
    if source_tokens <= limit:
        write_json(root/response_record, {
            "model": source.model, "stage": "compression", "status": "skipped",
            "reason": "source_within_target", "source_artifact_id": source.artifact_id,
            "source_tokens": source_tokens, "target_tokens": limit,
            "token_encoding": "o200k_base", "attempts": [],
        })
        return Guide(source.model, theory.id, 0, source.notes, kind="uncompressed",
                     source={**provenance, "compression_skipped": True, "guide_tokens": source_tokens},
                     condition=f"guide-{limit}"), None
    policy = policy or ModelPolicy(max_tokens=max(4096, 4*limit), reasoning="low")
    completion_cap = policy.max_tokens
    provenance.update(completion_cap=completion_cap, reasoning=policy.reasoning)
    prompt = render_prompt("exploration/prompts/compression.md", target_tokens=limit,
                           theory=theory.text, notes=source.notes)
    outcome = call_model(client, source.model, policy, max_attempts, root,
                    session, "compression",
                    prompt, RequestKind.CHEATSHEET)
    completion = outcome.completion
    provenance["guide_tokens"] = count_tokens(completion.content) if completion else 0
    tokens = completion.usage.completion_tokens if completion else None
    good = (normal_completion(outcome) and bool(completion.content.strip())
            and tokens is not None and tokens <= completion_cap)
    return Guide(source.model, theory.id, 0, completion.content if completion else "", kind="compressed",
                 status="succeeded" if good else "failed",
                 source=provenance,
                 condition=f"guide-{limit}"), outcome
