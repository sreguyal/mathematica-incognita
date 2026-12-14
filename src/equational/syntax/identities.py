"""Syntax — identities."""

from __future__ import annotations

import ast
import re


def parse_identity(text):
    """Parse only variables, parentheses, *, and one equality; never execute code."""
    if not isinstance(text, str) or len(text) > 4000:
        raise ValueError("an identity must be a string of at most 4000 characters")
    sides = text.replace("⋆", "*").replace("==", "=").split("=")
    if len(sides) != 2:
        raise ValueError("write one equation using * and =")

    def term(node):
        if isinstance(node, ast.Name) and re.fullmatch(r"[a-z][a-z0-9_]{0,15}", node.id):
            return ("var", node.id)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return ("op", "⋆", term(node.left), term(node.right))
        raise ValueError("terms allow only variables, parentheses, and *")

    try:
        trees = [ast.parse(side.strip(), mode="eval") for side in sides]
        if sum(sum(1 for _ in ast.walk(tree)) for tree in trees) > 300:
            raise ValueError("identity is too large")
        return ("eq", *(term(tree.body) for tree in trees))
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid identity syntax") from exc


def validate_identity(formula, operations=None):
    operations = {"⋆": 2} if operations is None else operations

    def term(value, depth=0):
        if depth > 64 or not isinstance(value, tuple) or not value:
            raise ValueError("invalid or excessively deep term")
        if value[0] == "var" and len(value) == 2 and isinstance(value[1], str) and re.fullmatch(r"[a-z][a-z0-9_]{0,15}", value[1]):
            return
        if (value[0] == "op" and len(value) >= 2 and value[1] in operations
                and len(value) == operations[value[1]] + 2):
            for child in value[2:]:
                term(child, depth + 1)
            return
        raise ValueError("term uses an undeclared operation or invalid variable")

    if not isinstance(formula, tuple) or len(formula) != 3 or formula[0] != "eq":
        raise ValueError("expected an equational identity")
    for side in formula[1:]:
        term(side)
