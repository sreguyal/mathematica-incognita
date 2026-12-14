"""The certified collection of questions used for one theory's exam."""

from __future__ import annotations

from dataclasses import dataclass

from equational.questions.question_objects import ALL_FAMILIES, SUBJECTS, Question
from equational.theories.records import Theory


MAX_BASIC_IMBALANCE = 2


def validate_exam_balance(exam):
    """Allow basic/equational offsets while keeping the whole exam balanced."""
    total = 0
    for subject in exam.families:
        questions = [q for q in exam.questions if q.candidate.family == subject]
        if not questions:
            raise ValueError(f"declared subject {subject} has no questions")
        difference = sum(1 if q.answer == "follows" else -1 for q in questions)
        if subject in ("basic", "equational"):
            if abs(difference) > MAX_BASIC_IMBALANCE:
                raise ValueError(f"{subject} answer counts may differ by at most {MAX_BASIC_IMBALANCE}")
        elif difference:
            raise ValueError(f"{subject} must have both labels in equal counts")
        total += difference
    if total:
        raise ValueError("the whole exam must be balanced; equational questions must offset basic imbalance")


@dataclass(frozen=True)
class Exam:
    theory: Theory
    questions: tuple[Question, ...]
    families: tuple[str, ...] = SUBJECTS

    def __post_init__(self):
        if (not self.families or len(set(self.families)) != len(self.families)
                or not set(self.families) <= set(ALL_FAMILIES)
                or any(question.candidate.family not in self.families for question in self.questions)):
            raise ValueError("exam has invalid or undeclared families")
        if not self.questions or len({question.candidate.key for question in self.questions}) != len(self.questions):
            raise ValueError("an exam needs distinct questions")
        if any(question.evidence.premises != question.candidate.premises(self.theory)
               for question in self.questions):
            raise ValueError("question certificate uses the wrong theory or additional assumptions")
