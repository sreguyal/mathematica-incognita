"""Certification — solvers."""

from __future__ import annotations

import cvc5
from cvc5 import Kind

from equational.certification.evidence import EntailmentCheck
from equational.certification.settings import SolverSettings
from equational.certification.vampire import run_vampire_proof, szs_status
from equational.proofs.records import EquationalDerivation
from equational.semantics.countermodels import find_countermodel
from equational.semantics.enumeration import ModelTableCharacterization
from equational.semantics.solver_outcomes import SolverUnknown, check_cvc5_result
from equational.semantics.tables import model_from_table
from equational.syntax.axioms import AxiomSpec
from equational.syntax.formulas import collect_vars
from equational.syntax.signature import DEFAULT_SIGNATURE
from equational.syntax.tptp import axioms_to_tptp_problem, formula_to_tptp


def check_entailment(
    premises: tuple[AxiomSpec, ...],
    conclusion: tuple,
    settings: SolverSettings,
    *,
    model_tables: tuple[ModelTableCharacterization, ...] = (),
    proof: EquationalDerivation | None = None,
) -> EntailmentCheck:
    """Try Vampire before fresh model search; quantified cvc5 is a final fallback."""

    if proof is not None:
        return EntailmentCheck(premises, conclusion, "proved", "rewrite_replay", proof=proof)
    if conclusion[1] == conclusion[2]:
        return EntailmentCheck(premises, conclusion, "proved", "reflexivity")
    for pool in model_tables:
        for table in pool.satisfying_nonisomorphic_models:
            if not model_from_table(table).satisfies(conclusion):
                return EntailmentCheck(premises, conclusion, "refuted", "exact_model_tables", countermodel=table)
    reasons = []
    problem = axioms_to_tptp_problem(tuple(a.formula for a in premises), formula_to_tptp(conclusion))
    output = None
    if not settings.countermodel_only:
        output = run_vampire_proof(problem, settings.vampire_timeout_seconds, mode=settings.vampire_mode)
        if szs_status(output) == "Theorem":
            return EntailmentCheck(premises, conclusion, "proved", "vampire",
                                   prover_input=problem, prover_output=output,
                                   detail=f"mode={settings.vampire_mode}; cores=1; time_limit={settings.vampire_timeout_seconds}s")
        reasons.append(f"Vampire ({settings.vampire_mode}) status: {szs_status(output)}")
    searched_sizes = {pool.carrier_size for pool in model_tables}
    for size in range(2, settings.max_carrier_size + 1):
        if size in searched_sizes:
            continue
        try:
            table = find_countermodel(
                premises=tuple(a.formula for a in premises), conclusion=conclusion,
                carrier_size=size, solver_timeout_ms=settings.solver_timeout_ms,
            )
        except SolverUnknown as exc:
            reasons.append(str(exc))
            continue
        if table is not None:
            return EntailmentCheck(premises, conclusion, "refuted", "cvc5_countermodel", countermodel=table)
    if settings.countermodel_only:
        return EntailmentCheck(premises, conclusion, "unresolved", "cvc5_countermodel",
                               detail="; ".join((*reasons, "No countermodel found within the finite search bounds")))
    try:
        proved = _cvc5_proves_target_portfolio(
            tuple(a.formula for a in premises), (conclusion,), settings.solver_timeout_ms,
        )
        if proved:
            return EntailmentCheck(premises, conclusion, "proved", "cvc5", prover_input=problem, prover_output="unsat")
        reasons.append("cvc5 returned SAT without a replayed finite countermodel")
    except SolverUnknown as exc:
        reasons.append(str(exc))
    return EntailmentCheck(
        premises, conclusion, "unresolved", "cvc5_vampire",
        prover_input=problem, prover_output=output, detail="; ".join(reasons),
    )


def _cvc5_proves_target_portfolio(
    retained_axioms: tuple[tuple, ...],
    theorem_targets: tuple[tuple, ...],
    timeout_ms: int,
) -> bool:
    """Prove universal equational targets with quantified cvc5 queries."""

    if not theorem_targets:
        raise ValueError("cvc5 entailment needs at least one theorem target")
    if timeout_ms < 1:
        raise ValueError("cvc5 entailment timeout must be positive")

    term_manager = cvc5.TermManager()
    solver = cvc5.Solver(term_manager)
    solver.setLogic("UF")
    solver.setOption("finite-model-find", "true")
    solver.setOption("incremental", "true")
    solver.setOption("tlimit-per", str(timeout_ms))

    carrier_sort = term_manager.mkUninterpretedSort("Carrier")
    operation_symbol = DEFAULT_SIGNATURE.operations[0].symbol
    operation = term_manager.mkConst(
        term_manager.mkFunctionSort(
            (carrier_sort, carrier_sort),
            carrier_sort,
        ),
        "star",
    )

    def term(value: tuple, variables: dict[str, object]):
        if value[0] == "var":
            return variables[value[1]]
        if (
            value[0] == "op"
            and value[1] == operation_symbol
            and len(value) == 4
        ):
            return term_manager.mkTerm(
                Kind.APPLY_UF,
                operation,
                term(value[2], variables),
                term(value[3], variables),
            )
        raise ValueError(f"unsupported cvc5 entailment term {value!r}")

    def formula(value: tuple, variables: dict[str, object]):
        kind = value[0]
        if kind == "eq":
            return term_manager.mkTerm(
                Kind.EQUAL,
                term(value[1], variables),
                term(value[2], variables),
            )
        if kind == "not":
            return term_manager.mkTerm(
                Kind.NOT,
                formula(value[1], variables),
            )
        if kind in {"and", "or", "impl"}:
            connective = {
                "and": Kind.AND,
                "or": Kind.OR,
                "impl": Kind.IMPLIES,
            }[kind]
            return term_manager.mkTerm(
                connective,
                formula(value[1], variables),
                formula(value[2], variables),
            )
        raise ValueError(f"unsupported cvc5 entailment formula {value!r}")

    def universal_closure(value: tuple):
        variable_names = tuple(sorted(collect_vars(value)))
        variables = {
            name: term_manager.mkVar(carrier_sort, name)
            for name in variable_names
        }
        body = formula(value, variables)
        if not variables:
            return body
        variable_list = term_manager.mkTerm(
            Kind.VARIABLE_LIST,
            *(variables[name] for name in variable_names),
        )
        return term_manager.mkTerm(Kind.FORALL, variable_list, body)

    for axiom in retained_axioms:
        solver.assertFormula(universal_closure(axiom))

    for target in theorem_targets:
        solver.push()
        solver.assertFormula(term_manager.mkTerm(
            Kind.NOT,
            universal_closure(target),
        ))
        result = check_cvc5_result(
            solver,
            context="cvc5 quantified target entailment",
        )
        solver.pop()
        if not result.isUnsat():
            return False
    return True
