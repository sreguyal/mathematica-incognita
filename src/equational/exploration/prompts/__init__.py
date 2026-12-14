"""Assemble exploration prompts without access to exam questions."""

from equational.prompt_templates import render_prompt


def exploration_prompt(theory, settings, certification):
    checker = ""
    if settings.checker_quota:
        checker = render_prompt("exploration/prompts/checker.md",
            checker_quota=settings.checker_quota,
            max_carrier_size=certification.max_carrier_size) + "\n\n"
    return render_prompt(f"exploration/prompts/{settings.mode}.md",
                         checker_section=checker, theory=theory.text)
