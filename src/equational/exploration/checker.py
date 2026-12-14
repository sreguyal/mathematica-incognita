"""Exploration — checker."""

from __future__ import annotations

from dataclasses import asdict
from itertools import product

from equational.certification.certifier import CertificationSettings, Certifier, validate_query
from equational.certification.evidence import EntailmentCheck
from equational.inference.json_response import json_response
from equational.semantics.tables import model_from_table
from equational.syntax.axioms import axioms
from equational.syntax.formulas import collect_vars
from equational.syntax.identities import parse_identity


def tool_definitions(max_carrier_size):
    equation = {"type": "string", "minLength": 1, "maxLength": 4000,
                "description": "Exactly one universally quantified equation, using variables, *, parentheses, and =. Expand derived notation; at most four variables and 63 term nodes per side."}
    properties = {
        "conclusion": equation,
        "assumptions": {"type": "array", "items": equation, "maxItems": 3,
                        "description": "Optional additional universally quantified laws. The given theory axioms are always included."},
    }
    return (
        {"type": "function", "function": {
            "name": "check_entailment",
            "description": "Check whether the theory plus optional assumptions entails one conclusion. Returns only proved, refuted_entail, or unresolved. No proof or countermodel is returned. Unresolved includes inconclusive searches and invalid requests; it never means false. Costs one check.",
            "parameters": {"type": "object", "properties": properties,
                           "required": ["conclusion"], "additionalProperties": False},
        }},
        {"type": "function", "function": {
            "name": "check_countermodel",
            "description": "Verify one supplied finite operation table as a countermodel to one conclusion under the theory plus optional assumptions. Does not search for another table. Returns only refuted_countermodel if valid, otherwise invalid_countermodel. No evidence or explanation is returned. Costs one check.",
            "parameters": {"type": "object", "properties": {**properties, "table": {
                "type": "array", "minItems": 1, "maxItems": max_carrier_size,
                "items": {"type": "array", "minItems": 1, "maxItems": max_carrier_size,
                          "items": {"type": "integer", "minimum": 0, "maximum": max_carrier_size-1}},
                "description": "A square table on carrier 0..n-1; table[i][j] is i*j. All entries must be in that carrier.",
            }}, "required": ["conclusion", "table"], "additionalProperties": False},
        }},
    )


def _evidence_record(check):
    record = asdict(check)
    if check.status == "refuted":
        model = model_from_table(check.countermodel)
        variables = sorted(collect_vars(check.conclusion))
        for values in product(range(model.size), repeat=len(variables)):
            assignment = dict(zip(variables, values))
            if not model.evaluate_formula(check.conclusion, assignment):
                record["falsifying_assignment"] = assignment
                break
    return record


class CheckerSession:
    def __init__(self, theory, quota, settings=CertificationSettings()):
        if type(quota) is not int or quota < 1:
            raise ValueError("checker quota must be a positive integer")
        self.theory, self.quota, self.used = theory, quota, 0
        self.checker = Certifier(settings)
        self.tools = tool_definitions(settings.max_carrier_size)
        self.last_result = None  # Private diagnostics; never sent to the explorer.

    @property
    def remaining(self):
        return self.quota - self.used

    def call(self, name, arguments) -> str:
        """Return only a verdict word; retain evidence separately for local logs."""
        if not self.remaining:
            self.last_result = {"status": "quota_exhausted", "detail": "No checks remain. Write your final guide.", "quota_remaining": 0}
            return "unresolved"
        self.used += 1
        try:
            result = self._check(name, arguments)
        except (ValueError, KeyError) as exc:
            result = {"status": "invalid_request", "detail": str(exc)}
        self.last_result = {**result, "quota_remaining": self.remaining}
        if result["status"] == "refuted":
            return "refuted_countermodel" if name == "check_countermodel" else "refuted_entail"
        if result["status"] == "invalid_request":
            return "invalid_countermodel" if name == "check_countermodel" else "unresolved"
        return result["status"]

    def _check(self, name, arguments):
        if name not in ("check_entailment", "check_countermodel"):
            raise ValueError("unknown checker function")
        if not isinstance(arguments, str):
            raise ValueError("tool arguments must be a JSON string")
        request = json_response(arguments)
        required = {"conclusion", "table"} if name == "check_countermodel" else {"conclusion"}
        if not isinstance(request, dict) or not required <= set(request) or set(request) - required - {"assumptions"}:
            raise ValueError("provide exactly one conclusion, optional assumptions, and a table only for check_countermodel")
        extra = request.get("assumptions", [])
        if not isinstance(extra, list) or len(extra) > 3:
            raise ValueError("assumptions must be a list of at most three equations")
        conclusion = parse_identity(request["conclusion"])
        premises = self.theory.axioms + axioms(tuple(parse_identity(s) for s in extra), "H")
        validate_query(premises, conclusion)
        if name == "check_entailment":
            return _evidence_record(self.checker.check(premises, conclusion))
        raw = request["table"]
        if (not isinstance(raw, list) or not 1 <= len(raw) <= self.checker.settings.max_carrier_size
                or any(not isinstance(row, list) or len(row) != len(raw) for row in raw)
                or any(type(entry) is not int or not 0 <= entry < len(raw) for row in raw for entry in row)):
            raise ValueError("table must be square, within the carrier-size limit, with integer entries in 0..n-1")
        table = tuple(tuple(row) for row in raw)
        model = model_from_table(table)
        violated = [a.id for a in premises if not model.satisfies(a.formula)]
        if violated:
            return {"status": "invalid_countermodel", "detail": "The table violates premises.", "violated_premises": violated}
        if model.satisfies(conclusion):
            return {"status": "invalid_countermodel", "detail": "The table satisfies the conclusion; it is not a countermodel."}
        return _evidence_record(EntailmentCheck(premises, conclusion, "refuted", "submitted_countermodel", countermodel=table))
