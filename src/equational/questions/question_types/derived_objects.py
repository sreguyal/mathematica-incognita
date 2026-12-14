"""Write candidates about one named derived operation or map."""

from equational.questions.question_objects import Candidate, Definition
from equational.questions.writing_utils.structural_library import (
    binary_derived_constructions,
    deduplicate,
    op,
    unary_derived_constructions,
)
from equational.theories.properties import binary_laws, unary_laws


def write_derived_object_candidates():
    candidates = []
    for name, construction in binary_derived_constructions().items():
        definition = Definition("p", ("x", "y"), construction)
        p = lambda left, right: ("op", "p", left, right)
        for property_name, law in binary_laws(p).items():
            candidates.append(Candidate(
                "derived_structure", name, property_name, law, (definition,),
                category_tag="operation_laws"))
    u = lambda value: ("op", "u", value)
    for name, construction in unary_derived_constructions().items():
        definition = Definition("u", ("x",), construction)
        for property_name, law in unary_laws(u, op).items():
            candidates.append(Candidate(
                "derived_structure", name, property_name, law, (definition,),
                category_tag="preservation" if property_name == "endomorphism" else "operation_laws"))
    return deduplicate(candidates)
