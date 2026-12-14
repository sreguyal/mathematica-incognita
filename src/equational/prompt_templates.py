"""Load the active Markdown prompts and substitute placeholders once."""

from importlib.resources import files
import re


def render_prompt(template, **values):
    """Keep inserted text literal and preserve the existing prompt whitespace."""
    text = files("equational").joinpath(template).read_text(encoding="utf-8")
    # The Markdown file's final newline is not part of the model prompt.
    text = text.removesuffix("\n")

    def replace(match):
        name = match.group(1)
        if name not in values:
            raise ValueError(f"unknown prompt placeholder: <<{name}>>")
        return str(values[name])

    return re.sub(r"<<([a-zA-Z_][a-zA-Z0-9_]*)>>", replace, text)
