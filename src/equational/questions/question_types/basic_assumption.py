"""Mine equational consequences under each named binary property."""

from equational.questions.question_types.assumption import AssumptionSettings, write_assumption_questions
from equational.syntax.formulas import identity_equivalence_key
from equational.theories.properties import BINARY_PROPERTIES


def write_basic_assumption_questions(theory, checker, *, settings=AssumptionSettings(), progress=None,
                                    min_countermodel_size=3):
    questions, diagnostics = write_assumption_questions(
        theory, checker, settings=settings, progress=progress,
        min_countermodel_size=min_countermodel_size,
        hypotheses=tuple(BINARY_PROPERTIES.values()))
    names = {identity_equivalence_key(formula): name for name, formula in BINARY_PROPERTIES.items()}
    for row in diagnostics["hypotheses"]:
        row["property"] = names[row["formula"]]
    return questions, diagnostics
