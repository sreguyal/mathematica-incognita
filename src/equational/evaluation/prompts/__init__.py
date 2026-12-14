"""Evaluation — prompts."""

from __future__ import annotations

from equational.prompt_templates import render_prompt


def answer_prompt(theory, candidate, notes=None):
    guide = "" if notes is None else "\n\n" + render_prompt(
        "evaluation/prompts/guide.md", notes=notes)
    return render_prompt("evaluation/prompts/answer.md", theory=theory.text,
                         guide_section=guide, question=candidate.text)
