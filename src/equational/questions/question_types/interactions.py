"""Write candidates about interactions among derived objects and image inputs."""

from equational.questions.question_objects import Candidate, Definition
from equational.questions.writing_utils.structural_library import (
    X,
    Y,
    Z,
    binary_derived_constructions,
    deduplicate,
    op,
    unary_derived_constructions,
)


def write_interaction_candidates():
    candidates = []
    p = lambda left, right: ("op", "p", left, right)
    u = lambda value: ("op", "u", value)
    for unary_name, unary_construction in unary_derived_constructions().items():
        unary_definition = Definition("u", ("x",), unary_construction)
        for binary_name, binary_construction in binary_derived_constructions().items():
            definitions = (
                unary_definition,
                Definition("p", ("x", "y"), binary_construction),
            )
            for template, law in {
                "preserves_derived_operation": ("eq", u(p(X, Y)), p(u(X), u(Y))),
                "associative_on_image_inputs": (
                    "eq", p(p(u(X), u(Y)), u(Z)), p(u(X), p(u(Y), u(Z)))),
            }.items():
                candidates.append(Candidate(
                    "derived_structure", f"{template}:{unary_name}:{binary_name}",
                    template, law, definitions,
                    category_tag="preservation" if template == "preserves_derived_operation" else "image_laws"))
        for template, law in {
            "left_left_commute_on_image": ("eq", op(Y, op(Z, u(X))), op(Z, op(Y, u(X)))),
            "right_right_commute_on_image": ("eq", op(op(u(X), Z), Y), op(op(u(X), Y), Z)),
            "left_right_commute_on_image": ("eq", op(Y, op(u(X), Z)), op(op(Y, u(X)), Z)),
        }.items():
            candidates.append(Candidate(
                "derived_structure", f"{template}:{unary_name}", template, law,
                (unary_definition,), category_tag="image_laws"))
    return deduplicate(candidates)
