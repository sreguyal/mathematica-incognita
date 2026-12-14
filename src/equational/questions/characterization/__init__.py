"""Annotate certified questions with shared mathematical resources."""

from equational.questions.characterization.difficulty import annotate_difficulty, annotate_witness_difficulty
from equational.questions.characterization.resources import annotate_resources, resource_coverage

__all__ = (
    "annotate_difficulty",
    "annotate_witness_difficulty",
    "annotate_resources",
    "resource_coverage",
)
