"""Experiments — analysis."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from equational.evaluation.scoring import score_exam
from equational.evaluation.statistics import mean_and_standard_error, difference_standard_error
from equational.questions.exam import validate_exam_balance
from equational.questions.question_objects import TRACKS


def aggregate(exams, guides, receivers, predictions, *, seed=0, include_baseline=True, guide_pairing="all"):
    if any(not guide.reusable for guide in guides):
        raise ValueError("cannot score an experiment until every assigned guide is usable")
    if any(p["status"] not in ("valid", "invalid", "truncated") for p in predictions):
        raise ValueError("cannot score an experiment with unresolved answer requests")
    for exam in exams:
        validate_exam_balance(exam)
    index, seen = defaultdict(list), set()
    for record in predictions:
        key = (record["receiver"], record["guide_id"], record["theory_id"], record["question_id"])
        identity = (*key, record.get("repetition", 0))
        if identity in seen:
            raise ValueError("duplicate prediction record")
        seen.add(identity)
        index[key].append(record)

    def run_scores(exam, panel, variants, track=None):
        questions = [q for q in exam.questions if track is None or q.track == track]
        runs = defaultdict(list)
        for receiver in panel:
            for guide_id in variants:
                for q in questions:
                    for row in index[receiver, guide_id, exam.theory.id, q.candidate.id_for(exam.theory)]:
                        run = row.get("repetition", 0) if guide_id is None else guide_id
                        runs[run].append(row["correct"])
        return [mean(values) for values in runs.values()]

    def uncertainty(panel, author, condition, track=None):
        guided = [run_scores(e, panel, [g.id for g in guides if
                  g.author == author and g.condition == condition and g.theory_id == e.theory.id], track)
                  for e in exams]
        _, guided_se = mean_and_standard_error(guided)
        baseline_se = (mean_and_standard_error([run_scores(e, panel, [None], track) for e in exams])[1]
                       if include_baseline else None)
        return {"baseline_standard_error": baseline_se, "assisted_standard_error": guided_se,
                "gain_standard_error": difference_standard_error(baseline_se, guided_se)}
    conditions = sorted({(g.author, g.condition) for g in guides})
    cells, rows, baselines, baseline_profiles = [], [], {}, {}
    if include_baseline:
        for receiver in receivers:
            baselines[receiver] = {}
            baseline_profiles[receiver] = {}
            for exam in exams:
                profile = score_exam(exam, lambda q: index[
                    receiver, None, exam.theory.id, q.candidate.id_for(exam.theory)])
                baseline_profiles[receiver][exam.theory.id] = profile
                baselines[receiver][exam.theory.id] = profile["accuracy"]
    for author, condition in conditions:
        author_cells = []
        for receiver in receivers:
            if guide_pairing == "own_model" and author != receiver:
                continue
            theories = []
            for exam in exams:
                variants = [g for g in guides if g.author == author and g.condition == condition and g.theory_id == exam.theory.id]
                if not variants:
                    raise ValueError("all guide authors must cover the same theories")
                families = {}
                for family in exam.families:
                    questions = [q for q in exam.questions if q.candidate.family == family]
                    assisted = [r for g in variants for q in questions
                                for r in index[receiver, g.id, exam.theory.id, q.candidate.id_for(exam.theory)]]
                    a = mean(r["correct"] for r in assisted)
                    baseline = ([r for q in questions for r in index[receiver, None, exam.theory.id,
                                      q.candidate.id_for(exam.theory)]]
                                if include_baseline else ())
                    b = mean(r["correct"] for r in baseline) if baseline else None
                    by_label = {}
                    for label in ("follows", "does_not_follow"):
                        baseline_label = [r["correct"] for r in baseline if r["truth"] == label]
                        assisted_label = [r["correct"] for r in assisted if r["truth"] == label]
                        by_label[label] = {
                            "baseline": mean(baseline_label) if baseline_label else None,
                            "assisted": mean(assisted_label) if assisted_label else None,
                        }
                    families[family] = {"baseline_accuracy": b, "assisted_accuracy": a,
                                        "gain": a-b if b is not None else None,
                                        "assisted_statuses": dict(Counter(r["status"] for r in assisted)),
                                        "by_label": by_label}
                baseline_profile = (baseline_profiles[receiver][exam.theory.id]
                                    if include_baseline else None)
                assisted_profile = score_exam(exam, lambda q: [r for g in variants
                    for r in index[receiver, g.id, exam.theory.id, q.candidate.id_for(exam.theory)]])
                tracks = {track: {"baseline_accuracy": (baseline_profile["tracks"][track]["accuracy"]
                                                         if baseline_profile else None),
                    "assisted_accuracy": assisted_profile["tracks"][track]["accuracy"],
                    "gain": (assisted_profile["tracks"][track]["accuracy"]
                             - baseline_profile["tracks"][track]["accuracy"]
                             if baseline_profile else None)}
                    for track in TRACKS}
                theories.append({"theory_id": exam.theory.id, "families": families, "tracks": tracks,
                                 "baseline_profile": baseline_profile, "assisted_profile": assisted_profile,
                                 "baseline_accuracy": (baseline_profile["accuracy"]
                                                       if baseline_profile else None),
                                 "assisted_accuracy": assisted_profile["accuracy"],
                                 "gain": (assisted_profile["accuracy"] - baseline_profile["accuracy"]
                                          if baseline_profile else None)})
            cell = {"author": author, "condition": condition, "receiver": receiver, "own_model": author == receiver,
                    "baseline_accuracy": (mean(t["baseline_accuracy"] for t in theories)
                                          if include_baseline else None),
                    "assisted_accuracy": mean(t["assisted_accuracy"] for t in theories),
                    "gain": (mean(t["gain"] for t in theories) if include_baseline else None),
                    **uncertainty([receiver], author, condition), "theories": theories,
                    "tracks": {track: {
                        "baseline_accuracy": (mean(t["tracks"][track]["baseline_accuracy"] for t in theories)
                                              if include_baseline else None),
                        "assisted_accuracy": mean(t["tracks"][track]["assisted_accuracy"] for t in theories),
                        "gain": (mean(t["tracks"][track]["gain"] for t in theories)
                                 if include_baseline else None),
                        **uncertainty([receiver], author, condition, track)}
                               for track in TRACKS}}
            author_cells.append(cell)
            cells.append(cell)
        if not author_cells:
            continue
        gains = ([mean(c["theories"][i]["gain"] for c in author_cells)
                  for i in range(len(exams))] if include_baseline else None)
        rows.append({"author": author, "condition": condition, "kind": next(g.kind for g in guides if g.author == author and g.condition == condition),
                     "assisted_accuracy": mean(c["assisted_accuracy"] for c in author_cells),
                     "baseline_accuracy": (mean(c["baseline_accuracy"] for c in author_cells)
                                           if include_baseline else None),
                     "gain": (mean(gains) if gains else None),
                     **uncertainty([c["receiver"] for c in author_cells], author, condition),
                     "guide_failures": sum(not g.reusable for g in guides if g.author == author and g.condition == condition),
                     "tracks": {track: {
                         "baseline_accuracy": (mean(c["tracks"][track]["baseline_accuracy"] for c in author_cells)
                                               if include_baseline else None),
                         "assisted_accuracy": mean(c["tracks"][track]["assisted_accuracy"] for c in author_cells),
                         "gain": (mean(c["tracks"][track]["gain"] for c in author_cells)
                                  if include_baseline else None)} for track in TRACKS}})
    return {"weighting": "raw question accuracy within each theory; equal theories and receivers; guide repetitions averaged within theory",
            "failure_policy": "guide preparation failures block evaluation; unresolved answer requests block scoring; invalid and truncated answers count as incorrect",
            "uncertainty": "one standard error from independent repetitions within each fixed theory; no bootstrap; unavailable for singleton conditions",
            "baselines": baselines, "baseline_profiles": baseline_profiles, "cells": cells, "rows": rows,
            "track_interpretation": "deduction = proved identity; refutation = identity with a checked countermodel. Binary labels do not certify receiver witness use.",
            "constant_label_baseline": {"always_follows": .5, "always_does_not_follow": .5},
            "cluster_interpretation": "overlapping known sufficient resources, not independent tasks or necessary knowledge",
            "statuses": dict(Counter(r["status"] for r in predictions))}
