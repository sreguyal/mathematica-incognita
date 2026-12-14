"""One explicit writer for each scored question subject."""

from equational.questions.question_types.basic_assumption import write_basic_assumption_questions
from equational.questions.question_types.assumption import AssumptionSettings, write_assumption_questions
from equational.questions.question_types.axiom_ablation import (
    annotate_ablation_profiles,
    write_axiom_ablation_candidates,
)
from equational.questions.question_types.basic import write_basic_candidates
from equational.questions.question_types.derived_objects import write_derived_object_candidates
from equational.questions.question_types.interactions import write_interaction_candidates

__all__ = (
    "AssumptionSettings",
    "annotate_ablation_profiles",
    "write_assumption_questions",
    "write_basic_assumption_questions",
    "write_axiom_ablation_candidates",
    "write_basic_candidates",
    "write_derived_object_candidates",
    "write_interaction_candidates",
)
