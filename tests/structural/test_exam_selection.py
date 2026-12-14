from collections import Counter
from types import SimpleNamespace
import unittest

from equational.questions.exam import validate_exam_balance
from equational.questions.exam_generation import ExamSettings
from equational.questions.selection.exam_selection import select_exam_questions
from equational.syntax.identities import parse_identity


def candidate(subject, answer, index, *, template="identity", topic=None, difficult=True, lemma=None):
    return SimpleNamespace(
        answer=answer,
        candidate=SimpleNamespace(family=subject, template=template,
            topic=topic or f"{subject}:{answer}:{index}",
            expanded=parse_identity("x*y=y*x")),
        provenance={
            "difficulty": {"rewrite_steps_lower_bound": 3 if difficult else None,
                           "countermodel_size_lower_bound": 3 if difficult else 2},
            "known_lemma_ids": [lemma] if lemma else [], "known_model_ids": [],
            "generation_sources": [{"kind": "test"}],
        },
    )


def pool(subject, true, false):
    return [candidate(subject, answer, i, lemma="shared" if subject == "equational"
                      and answer == "follows" and i < 2 else None)
            for answer, count in (("follows", true), ("does_not_follow", false))
            for i in range(count)]


class ExamSelectionTests(unittest.TestCase):
    def test_basic_coverage_and_equational_offsets(self):
        cases = (
            ((3, 1), (3, 1), (3, 5)),
            ((5, 2), (4, 2), (3, 5)),
            ((0, 6), (0, 2), (5, 3)),
            ((1, 0), (1, 0), (3, 4)),
            ((0, 1), (0, 1), (4, 3)),
            ((3, 3), (3, 3), (4, 4)),
            ((5, 3), (5, 3), (3, 5)),
            ((4, 4), (4, 4), (4, 4)),
            ((0, 0), (0, 0), (4, 4)),
        )
        for available, basic, equational in cases:
            with self.subTest(available=available):
                selected = select_exam_questions(
                    pool("basic", *available) + pool("equational", 8, 8), ExamSettings())
                for subject, expected in (("basic", basic), ("equational", equational)):
                    counts = Counter(q.answer for q in selected if q.candidate.family == subject)
                    self.assertEqual((counts["follows"], counts["does_not_follow"]), expected)
                self.assertEqual(sum(q.answer == "follows" for q in selected)*2, len(selected))
                self.assertEqual(sum(bool(q.provenance["known_lemma_ids"]) for q in selected), 2)

    def test_basic_priority_and_difficulty_filters(self):
        names = ("mediality", "left_absorption", "right_absorption", "idempotence",
                 "associativity", "commutativity")
        basics = [candidate("basic", "does_not_follow", i, template=name)
                  for i, name in enumerate(names)]
        selected = select_exam_questions(basics + pool("equational", 8, 8), ExamSettings())
        self.assertEqual({q.candidate.template for q in selected if q.candidate.family == "basic"},
                         {"associativity", "commutativity"})
        for q in basics:
            if q.candidate.template != "mediality":
                q.provenance["difficulty"]["countermodel_size_lower_bound"] = 2
        selected = select_exam_questions(basics + pool("equational", 8, 8), ExamSettings())
        self.assertEqual([q.candidate.template for q in selected if q.candidate.family == "basic"],
                         ["mediality"])

    def test_equational_pairs_reserve_topic_capacity_for_offset(self):
        equations = [
            candidate("equational", "follows", 0, topic="shared"),
            candidate("equational", "follows", 1, topic="independent"),
            candidate("equational", "does_not_follow", 0, topic="shared"),
            candidate("equational", "does_not_follow", 1, topic="shared"),
            candidate("equational", "does_not_follow", 2, topic="other"),
        ]
        selected = select_exam_questions(pool("basic", 2, 0) + equations,
                                        ExamSettings(per_subject=4, max_per_topic=2))
        self.assertEqual(len(selected), 6)
        self.assertIn(equations[1], selected)
        self.assertNotIn(equations[0], selected)
        self.assertEqual(Counter(q.answer for q in selected), {"follows": 3, "does_not_follow": 3})
        self.assertTrue(all(count <= 2 for count in Counter(q.candidate.topic for q in selected).values()))

    def test_unavailable_eligible_offset_leaves_equational_shortfall(self):
        equations = pool("equational", 5, 1)
        equations.append(candidate("equational", "does_not_follow", 1, difficult=False))
        selected = select_exam_questions(pool("basic", 2, 0) + equations, ExamSettings())
        self.assertEqual(Counter(q.candidate.family for q in selected), {"basic": 2})
        with self.assertRaisesRegex(ValueError, "whole exam must be balanced"):
            validate_exam_balance(SimpleNamespace(questions=selected, families=("basic",)))

    def test_balance_validation_rejects_unoffset_or_excessive_imbalance(self):
        for basic, equational in (((1, 0), (4, 4)), ((3, 0), (1, 4))):
            with self.subTest(basic=basic, equational=equational), self.assertRaises(ValueError):
                validate_exam_balance(SimpleNamespace(
                    questions=pool("basic", *basic) + pool("equational", *equational),
                    families=("basic", "equational")))


if __name__ == "__main__":
    unittest.main()
