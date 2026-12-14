"""Experiments — design."""

from __future__ import annotations

from dataclasses import asdict

from equational.inference.policy import ModelPolicy
from equational.questions.exam import validate_exam_balance


def validate_design(exams, explorers, receivers, protocol, guides):
    if not exams or not receivers:
        raise ValueError("evaluation needs admitted theories and a receiver panel")
    if protocol.plots and len({p.max_tokens for p in receivers.values()}) != 1:
        raise ValueError("completion plots need a common receiver output cap")
    theory_ids = {e.theory.id for e in exams}
    if len(theory_ids) != len(exams):
        raise ValueError("evaluation repeats a theory")
    if not protocol.include_baseline and not explorers and not guides:
        raise ValueError("a guided-only evaluation needs fresh exploration or supplied guides")
    for model, policy in {**explorers, **receivers}.items():
        if not isinstance(model, str) or not model.strip() or not isinstance(policy, ModelPolicy):
            raise ValueError("model policies must have nonempty model IDs")
    if protocol.guide_pairing == "own_model" and (set(explorers) | {g.author for g in guides}) - set(receivers):
        raise ValueError("own_model guides need a matching receiver; use guide_pairing: all for transfer experiments")
    for exam in exams:
        validate_exam_balance(exam)
    seen = set()
    plot_origins, plot_repeats = set(), set()
    for g in guides:
        key = g.author, g.condition, g.theory_id, g.repetition
        if (not g.author or g.author in explorers or g.theory_id not in theory_ids or key in seen
                or type(g.repetition) is not int or g.repetition < 0 or not g.reusable):
            raise ValueError("invalid, duplicate, or incomplete supplied guide")
        seen.add(key)
        if protocol.plots and g.author in receivers:
            repeat = g.author, g.theory_id, g.repetition
            origin = (g.author, g.theory_id, g.source.get("source_artifact_id")
                      or (g.artifact.artifact_id if g.artifact else None) or g.source.get("file_sha256") or g.id)
            if repeat in plot_repeats or origin in plot_origins:
                raise ValueError("completion plots need independent guides, with one guide per model/theory/repetition")
            plot_repeats.add(repeat)
            plot_origins.add(origin)
    if (protocol.plots and not protocol.include_baseline
            and not (set(explorers) & set(receivers) or any(g.author in receivers for g in guides))):
        raise ValueError("completion plots need baseline or own-model guided results; use plots: false for transfer-only runs")
    for author, condition in {(g.author, g.condition) for g in guides}:
        if {g.theory_id for g in guides if g.author == author and g.condition == condition} != theory_ids:
            raise ValueError("each supplied guide author must cover all selected theories")
        if len({g.kind for g in guides if g.author == author and g.condition == condition}) != 1:
            raise ValueError("an author cannot mix guide conditions")
        repeats = {tuple(sorted(g.repetition for g in guides if g.author == author and g.condition == condition and g.theory_id == t)) for t in theory_ids}
        if len(repeats) != 1:
            raise ValueError("supplied guide repetitions must cover the same theories")


def experiment_plan(exams, explorers, receivers, protocol, guides=()):
    validate_design(exams, explorers, receivers, protocol, guides)
    protocol_record = asdict(protocol)
    # Preserve existing default-run fingerprints so saved studies can resume.
    if protocol.exploration_mode == "exploration":
        protocol_record.pop("exploration_mode")
    guide_count = len(explorers)*len(exams)*protocol.repetitions
    research = guide_count
    compression = guide_count
    baseline = (len(receivers)*sum(len(e.questions) for e in exams)*protocol.repetitions
                if protocol.include_baseline else 0)
    assisted = sum(len(e.questions)*(sum(protocol.guide_pairing == "all" or author == receiver
                        for author in explorers)*protocol.repetitions
                    + sum(g.theory_id == e.theory.id and (protocol.guide_pairing == "all" or g.author == receiver)
                          for g in guides)) for receiver in receivers for e in exams)
    return {"exploration_guides": guide_count, "max_exploration_calls": research,
            "max_compression_calls": compression, "baseline_calls": baseline, "assisted_calls": assisted,
            "max_total_calls_before_retries": research+compression+baseline+assisted,
            "max_calls_including_retries": (research+compression+baseline+assisted)*protocol.max_attempts,
            "protocol": protocol_record, "explorers": {m: asdict(p) for m, p in explorers.items()},
            "receivers": {m: asdict(p) for m, p in receivers.items()},
            "concurrency_per_model": {m: min(panel[m].concurrency for panel in (explorers, receivers) if m in panel)
                                      for m in set(explorers) | set(receivers)},
            "receiver_budget_semantics": (
                "reasoning + answer <= receiver output ceiling; all guide input excluded from ceiling"),
            "theories": [e.theory.id for e in exams], "supplied_guides": [g.id for g in guides]}
