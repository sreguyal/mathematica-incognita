"""Syntax — formulas."""

from __future__ import annotations


def term_repr(t) -> str:
    if t[0] == "var":
        return t[1]
    if t[0] == "op":
        symbol, args = t[1], t[2:]
        if len(args) == 0:
            return symbol
        if len(args) == 1:
            return f"{symbol}({term_repr(args[0])})"
        if len(args) == 2:
            return f"({term_repr(args[0])} {symbol} {term_repr(args[1])})"
        raise ValueError(f"Unsupported op arity {len(args)} for {symbol!r}")
    raise ValueError(f"Unknown term: {t[0]}")


def term_depth(t) -> int:
    if t[0] == "var":
        return 0
    if t[0] == "op":
        args = t[2:]
        if not args:
            return 0  # constant has the depth of a leaf
        return 1 + max(term_depth(a) for a in args)
    raise ValueError(f"Unknown term: {t[0]}")


def term_node_count(term: tuple) -> int:
    """Count variable and operation nodes in a term."""

    if term[0] == "var":
        return 1
    if term[0] == "op":
        return 1 + sum(term_node_count(argument) for argument in term[2:])
    raise ValueError(f"Unknown term: {term[0]}")


def canonical_variable_name(index: int) -> str:
    """Conventional names for generated variables, with no numbered-v namespace."""
    if type(index) is not int or index < 0:
        raise ValueError("variable index must be a nonnegative integer")
    return ("x", "y", "z", "w")[index] if index < 4 else f"x{index + 1}"


def identity_equivalence_key(formula: tuple) -> tuple:
    """Canonicalize up to renaming and reversal, using x, y, z, w, x5, ... ."""

    if formula[0] != "eq":
        raise ValueError("identity equivalence requires an equation")

    def oriented_key(left: tuple, right: tuple) -> tuple:
        variable_names: dict[str, str] = {}

        def normalize(term: tuple) -> tuple:
            if term[0] == "var":
                name = variable_names.setdefault(
                    term[1],
                    canonical_variable_name(len(variable_names)),
                )
                return ("var", name)
            if term[0] == "op":
                return (
                    term[0],
                    term[1],
                    *(normalize(argument) for argument in term[2:]),
                )
            raise ValueError(f"unsupported identity term {term!r}")

        return ("eq", normalize(left), normalize(right))

    return min(
        oriented_key(formula[1], formula[2]),
        oriented_key(formula[2], formula[1]),
    )


def formula_repr(f) -> str:
    k = f[0]
    if k == "eq":
        return f"{term_repr(f[1])} = {term_repr(f[2])}"
    if k == "rel":
        symbol, args = f[1], f[2:]
        if len(args) == 2:
            return f"{term_repr(args[0])} {symbol} {term_repr(args[1])}"
        raise ValueError(f"Unsupported rel arity {len(args)} for {symbol!r}")
    if k == "not":
        return f"¬({formula_repr(f[1])})"
    if k == "impl":
        return f"({formula_repr(f[1])} → {formula_repr(f[2])})"
    if k == "and":
        return f"({formula_repr(f[1])} ∧ {formula_repr(f[2])})"
    if k == "or":
        return f"({formula_repr(f[1])} ∨ {formula_repr(f[2])})"
    raise ValueError(f"Unknown formula: {k}")


def formula_uses_op(f) -> bool:
    """True if the formula contains *any* operator symbol (including
    nullary constants). The pre-signature version only checked for ⋆;
    the multi-symbol generalization keeps the same intent — "does this
    axiom use the operation side of the signature?" — across however
    many ops are declared."""
    k = f[0]
    if k == "eq":
        return _term_uses_op(f[1]) or _term_uses_op(f[2])
    if k == "rel":
        return any(_term_uses_op(a) for a in f[2:])
    if k in ("impl", "and", "or"):
        return formula_uses_op(f[1]) or formula_uses_op(f[2])
    if k == "not":
        return formula_uses_op(f[1])
    return False


def formula_uses_rel(f) -> bool:
    """True if the formula contains any relation atom."""
    k = f[0]
    if k == "rel":
        return True
    if k in ("impl", "and", "or"):
        return formula_uses_rel(f[1]) or formula_uses_rel(f[2])
    if k == "not":
        return formula_uses_rel(f[1])
    return False


def _term_uses_op(t) -> bool:
    if t[0] == "var":
        return False
    if t[0] == "op":
        return True
    return False


def term_op_symbols(t) -> set:
    """The set of operator symbols appearing in a term."""
    if t[0] == "var":
        return set()
    if t[0] == "op":
        symbol, args = t[1], t[2:]
        result = {symbol}
        for a in args:
            result |= term_op_symbols(a)
        return result
    raise ValueError(f"Unknown term: {t[0]}")


def formula_symbols(f) -> set:
    """The set of all signature symbols (operators + relations) appearing
    in a formula. Used by the cross-signature bridge check to build the
    co-occurrence graph over declared symbols."""
    k = f[0]
    if k == "eq":
        return term_op_symbols(f[1]) | term_op_symbols(f[2])
    if k == "rel":
        symbol, args = f[1], f[2:]
        result = {symbol}
        for a in args:
            result |= term_op_symbols(a)
        return result
    if k in ("impl", "and", "or"):
        return formula_symbols(f[1]) | formula_symbols(f[2])
    if k == "not":
        return formula_symbols(f[1])
    return set()


def collect_vars(node) -> set:
    """Collect all variable names from a term or formula."""
    if not isinstance(node, tuple):
        return set()
    k = node[0]
    if k == "var":
        return {node[1]}
    if k == "op":
        result: set = set()
        for a in node[2:]:
            result |= collect_vars(a)
        return result
    if k == "eq":
        return collect_vars(node[1]) | collect_vars(node[2])
    if k == "rel":
        result = set()
        for a in node[2:]:
            result |= collect_vars(a)
        return result
    if k in ("impl", "and", "or"):
        return collect_vars(node[1]) | collect_vars(node[2])
    if k == "not":
        return collect_vars(node[1])
    return set()


def _all_assignments(variables: list, n: int):
    if not variables:
        yield {}
        return
    v, rest = variables[0], variables[1:]
    for val in range(n):
        for sub in _all_assignments(rest, n):
            yield {v: val, **sub}
