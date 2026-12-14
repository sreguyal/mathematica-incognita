"""Concrete proof replay and anti-unification without synthesis."""

from dataclasses import replace
import unittest

from equational.proofs.records import EquationalDerivation
from equational.proofs.records import RewriteStep
from equational.proofs.rewriting import anti_unify
from equational.proofs.rewriting import identity_substitution
from equational.proofs.rewriting import instantiate_term
from equational.proofs.rewriting import replay_equational_derivation


class EquationalProofTests(unittest.TestCase):
    def test_anti_unification_reconstructs_both_inputs(self):
        u, x, y = (("var", name) for name in ("u", "x", "y"))
        first = ("eq", ("op", "⋆", u, x), x)
        second = ("eq", ("op", "⋆", u, y), y)

        general, first_substitution, second_substitution = anti_unify(
            first,
            second,
        )

        def instantiate(formula, substitution):
            mapping = dict(substitution)
            return (
                "eq",
                instantiate_term(formula[1], mapping),
                instantiate_term(formula[2], mapping),
            )

        self.assertEqual(instantiate(general, first_substitution), first)
        self.assertEqual(instantiate(general, second_substitution), second)

    def test_reverse_rewrite_application_replays(self):
        x, y, z = (("var", name) for name in "xyz")
        left = ("op", "⋆", ("op", "⋆", x, y), z)
        right = ("op", "⋆", x, ("op", "⋆", y, z))
        rule = ("eq", left, right)
        derivation = EquationalDerivation(
            (right, left),
            (RewriteStep(
                "associativity",
                identity_substitution(rule),
                reverse=True,
            ),),
        )

        self.assertEqual(
            replay_equational_derivation(
                ("eq", right, left),
                derivation,
                {"associativity": rule},
            ),
            (right, left),
        )

    def test_contextual_replay_rejects_tampered_steps(self):
        x, y = (("var", name) for name in "xy")
        def star(a, b):
            return ("op", "⋆", a, b)
        rule = ("eq", star(x, y), star(y, x))
        source, destination = star(star(x, y), x), star(star(y, x), x)
        conclusion = ("eq", source, destination)
        step = RewriteStep("comm", identity_substitution(rule), path=(0,))
        proof = EquationalDerivation((source, destination), (step,))
        self.assertEqual(replay_equational_derivation(conclusion, proof, {"comm": rule}), proof.nodes)
        for bad in (replace(step, path=(1,)), replace(step, rule_id="missing"),
                    replace(step, substitution=(("x", x), ("y", x)))):
            with self.assertRaises(ValueError):
                replay_equational_derivation(conclusion, replace(proof, steps=(bad,)), {"comm": rule})
