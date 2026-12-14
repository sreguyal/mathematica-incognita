"""Evaluation — scoring."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from equational.questions.exam import validate_exam_balance
from equational.questions.question_objects import TRACKS


def answer_statistics(rows):
    statuses = dict(Counter(r["status"] for r in rows))
    tokens = [(r.get("usage") or {}).get("completion_tokens") for r in rows]
    return {"answers": len(rows), "accuracy": mean(r["correct"] for r in rows) if rows else None,
            "completion_rate": statuses.get("valid", 0)/len(rows) if rows else None, "statuses": statuses,
            "completed_wrong": sum(r["status"] == "valid" and not r["correct"] for r in rows),
            "mean_completion_tokens": mean(tokens) if tokens and all(n is not None for n in tokens) else None}


def score_exam(exam, answers):
    """Score raw answer accuracy, with subject and private-track breakdowns."""
    validate_exam_balance(exam)
    tracks = {}
    for track in TRACKS:
        subjects = {}
        for subject in exam.families:
            questions = [q for q in exam.questions if q.track == track and q.candidate.family == subject]
            subjects[subject] = answer_statistics([r for q in questions for r in answers(q)])
        tracks[track] = {
            "accuracy": answer_statistics([
                r for q in exam.questions if q.track == track for r in answers(q)
            ])["accuracy"],
            "subjects": subjects,
        }
    clusters = {}
    for kind, field in (("lemma", "known_lemma_ids"), ("model", "known_model_ids")):
        ids = sorted({key for q in exam.questions for key in q.provenance.get(field, ())})
        for key in ids:
            questions = [q for q in exam.questions if key in q.provenance.get(field, ())]
            clusters[f"{kind}:{key}"] = {"kind": kind, "questions": len(questions),
                **answer_statistics([r for q in questions for r in answers(q)])}
    overall = answer_statistics([r for q in exam.questions for r in answers(q)])
    overall.update(tracks=tracks, known_resource_clusters=clusters)
    return overall
