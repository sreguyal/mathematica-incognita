"""Characterize shared proof and countermodel resources."""

from __future__ import annotations

from dataclasses import replace

from equational.persistence import digest, freeze
from equational.semantics.tables import canonical_binary_table, model_from_table
from equational.syntax.formulas import identity_equivalence_key


def annotate_resources(theory, pool, lemmas):
    models = {}
    for q in pool:
        if q.evidence.countermodel:
            table = canonical_binary_table(q.evidence.countermodel)
            models.setdefault(digest(table), {"table": table})
    interpreted = {key: model_from_table(row["table"]) for key, row in models.items()}
    branches = {q.candidate.premise_scope: q.candidate.premises(theory) for q in pool}
    compatible = {scope: [key for key, model in interpreted.items()
                          if all(model.satisfies(a.formula) for a in premises)]
                  for scope, premises in branches.items()}
    annotated = []
    by_key = {q.candidate.key: q for q in pool}
    for q in pool:
        provenance = dict(q.provenance)
        provenance["known_model_ids"] = [key for key in compatible[q.candidate.premise_scope]
            if q.track == "refutation" and not interpreted[key].satisfies(q.candidate.expanded)]
        if q.candidate.assumptions:
            base = by_key.get(((), identity_equivalence_key(q.candidate.expanded)))
            if base:
                provenance["boundary"] = {"unconditional_question_id": base.candidate.id_for(theory),
                    "status_changes": base.answer != q.answer, "unconditional_answer": base.answer}
        annotated.append(replace(q, provenance=provenance))
    return annotated, {"models": models, "lemmas": lemmas}


def resource_coverage(theory, selected, resources):
    result = {"interpretation": "known sufficient resources; overlapping coverage, not necessary knowledge",
              "models": {}, "lemmas": {}}
    for kind, field in (("models", "known_model_ids"), ("lemmas", "known_lemma_ids")):
        for key, resource in resources[kind].items():
            ids = [q.candidate.id_for(theory) for q in selected if key in q.provenance[field]]
            if ids:
                result[kind][key] = {**resource, "question_ids": ids}
                if kind == "lemmas":
                    formula = identity_equivalence_key(freeze(resource["evidence"]["conclusion"]))
                    result[kind][key]["also_exam_claim"] = any(
                        not q.candidate.assumptions and not q.candidate.omitted_axioms
                        and identity_equivalence_key(q.candidate.expanded) == formula
                        for q in selected)
    negatives = sum(q.track == "refutation" for q in selected)
    result["largest_known_model_fraction_of_refutations"] = (
        max((len(r["question_ids"]) for r in result["models"].values()), default=0)/negatives if negatives else None)
    return result
