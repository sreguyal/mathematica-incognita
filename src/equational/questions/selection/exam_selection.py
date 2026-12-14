"""Select a balanced exam from the certified candidate pool."""

from __future__ import annotations

from collections import Counter, defaultdict
from random import Random

from equational.questions.exam import MAX_BASIC_IMBALANCE
from equational.questions.question_objects import SUBJECTS
from equational.syntax.formulas import collect_vars, term_depth, term_node_count


def question_shape(q):
    f = q.candidate.expanded
    return sum(term_node_count(t) for t in f[1:]), len(collect_vars(f)), max(term_depth(t) for t in f[1:])


def meets_difficulty_threshold(q, settings):
    difficulty = q.provenance.get("difficulty", {})
    if q.answer == "follows":
        lower_bound = difficulty.get("rewrite_steps_lower_bound")
        return lower_bound is not None and lower_bound >= settings.min_rewrite_steps
    size = difficulty.get("countermodel_size_lower_bound", difficulty.get("smallest_countermodel_size"))
    return size is not None and size >= settings.min_countermodel_size


def _select_ablation_questions(ordered, settings):
    """Balance the subject, requiring both answers for at least one omission."""
    follows = [q for q in ordered
               if q.candidate.family == "axiom_ablation" and q.answer == "follows"]
    negatives = [q for q in ordered
                 if q.candidate.family == "axiom_ablation" and q.answer == "does_not_follow"]
    chosen, used_formulas = [], set()
    topic_counts, cell_counts = Counter(), Counter()
    for _ in range(settings.per_subject // 2):
        pairs = [(a, b) for a in follows for b in negatives
                 if (chosen or a.candidate.omitted_axioms == b.candidate.omitted_axioms)
                 and topic_counts[a.candidate.topic] < settings.max_per_topic
                 and topic_counts[b.candidate.topic] + (a.candidate.topic == b.candidate.topic)
                     < settings.max_per_topic]
        if not pairs:
            break
        def rank(pair):
            return (
                sum(cell_counts[q.candidate.omitted_axioms, q.answer] for q in pair),
                sum(q.candidate.expanded in used_formulas for q in pair),
                pair[0].candidate.expanded == pair[1].candidate.expanded,
                sum(topic_counts[q.candidate.topic] for q in pair),
                tuple((repr(q.candidate.expanded), q.candidate.topic) for q in pair),
            )
        a, b = min(pairs, key=rank)
        chosen.extend((a, b))
        follows.remove(a)
        negatives.remove(b)
        used_formulas.update(q.candidate.expanded for q in (a, b))
        topic_counts.update(q.candidate.topic for q in (a, b))
        cell_counts.update((q.candidate.omitted_axioms, q.answer) for q in (a, b))
    return chosen


def _select_basic_questions(ordered, settings):
    """Maximize named-law coverage with a small permitted answer imbalance."""
    priorities = {name: index for index, name in enumerate(
        ("commutativity", "associativity", "idempotence"))}
    ranked = sorted((q for q in ordered if q.candidate.family == "basic"), key=lambda q: (
        priorities.get(q.candidate.template, len(priorities)), q.candidate.template))
    topics, available = Counter(), []
    for q in ranked:
        if topics[q.candidate.topic] < settings.max_per_topic:
            available.append(q)
            topics[q.candidate.topic] += 1
    follows = [q for q in available if q.answer == "follows"]
    negatives = [q for q in available if q.answer == "does_not_follow"]
    counts = [(true, false)
              for true in range(min(len(follows), settings.per_subject) + 1)
              for false in range(min(len(negatives), settings.per_subject) + 1)
              if true + false <= settings.per_subject
              and abs(true - false) <= MAX_BASIC_IMBALANCE]
    true, false = min(counts, key=lambda pair: (-sum(pair), abs(pair[0] - pair[1])))
    return follows[:true] + negatives[:false]


def _select_subject_questions(ordered, category, settings, *, imbalance=0):
    """Select pairs plus a reserved answer offset, within the subject cap."""
    follows = [q for q in ordered if q.candidate.family == category and q.answer == "follows"]
    does_not_follow = [q for q in ordered
                      if q.candidate.family == category and q.answer == "does_not_follow"]
    topics, templates, source_counts, model_profiles = Counter(), Counter(), Counter(), Counter()
    tags, assumption_valuations = Counter(), Counter()
    chosen = []
    # Keep a small actual reuse cluster, not an entire category of one lemma.
    preferred = []
    if category == "equational" and settings.per_subject >= 4:
        groups = defaultdict(list)
        for q in follows:
            for key in q.provenance["known_lemma_ids"]:
                groups[key].append(q)
        reusable = [group for _, group in sorted(groups.items()) if len(group) >= 2]
        if reusable:
            preferred = reusable[0][:2]

    extra_pool = follows if imbalance > 0 else does_not_follow

    def offset_fits(pair=()):
        if not imbalance:
            return True
        used = topics + Counter(q.candidate.topic for q in pair)
        remaining = Counter(q.candidate.topic for q in extra_pool if q not in pair)
        return sum(min(count, max(0, settings.max_per_topic - used[topic]))
                   for topic, count in remaining.items()) >= abs(imbalance)

    def add(q):
        chosen.append(q)
        (follows if q.answer == "follows" else does_not_follow).remove(q)
        if q in preferred:
            preferred.remove(q)
        if category == "derived_structure":
            tags[q.candidate.category_tag] += 1
        if category == "assumptions":
            assumption_valuations[q.candidate.assumptions, q.answer] += 1
        topics[q.candidate.topic] += 1
        templates[q.candidate.template] += 1
        source_counts.update(s["kind"] for s in q.provenance["generation_sources"])
        if q.answer == "does_not_follow":
            model_profiles[tuple(q.provenance["known_model_ids"])] += 1

    if not offset_fits():
        # The required equational subject will report a shortfall; do not
        # admit an unbalanced exam or relax candidate eligibility.
        return []
    for _ in range((settings.per_subject - abs(imbalance)) // 2):
        pairs = [(a, b) for a in follows for b in does_not_follow
                 if topics[a.candidate.topic] < settings.max_per_topic
                 and topics[b.candidate.topic]+(a.candidate.topic == b.candidate.topic) < settings.max_per_topic
                 and (category != "assumptions" or all(
                     assumption_valuations[q.candidate.assumptions, q.answer]
                     < settings.max_per_assumption_valuation for q in (a, b)))
                 and offset_fits((a, b))]
        if not pairs:
            break
        def rank(pair):
            a, b = pair
            kinds = {s["kind"] for q in pair for s in q.provenance["generation_sources"]}
            return (bool(preferred) and a not in preferred,
                    sum(tags[q.candidate.category_tag] for q in pair)
                    if category == "derived_structure" else 0,
                    topics[a.candidate.topic]+topics[b.candidate.topic],
                    -len(kinds-set(source_counts)),
                    sum(source_counts[k] for k in kinds),
                    a.candidate.template != b.candidate.template,
                    model_profiles[tuple(b.provenance["known_model_ids"])],
                    templates[a.candidate.template]+templates[b.candidate.template],
                    sum(abs(x-y) for x, y in zip(question_shape(a), question_shape(b))))
        a, b = min(pairs, key=rank)
        add(a)
        add(b)
    for _ in range(abs(imbalance)):
        available = [q for q in extra_pool if topics[q.candidate.topic] < settings.max_per_topic]
        def rank_extra(q):
            kinds = {s["kind"] for s in q.provenance["generation_sources"]}
            return (bool(preferred) and q.answer == "follows" and q not in preferred,
                    topics[q.candidate.topic], -len(kinds-set(source_counts)),
                    sum(source_counts[k] for k in kinds),
                    model_profiles[tuple(q.provenance["known_model_ids"])]
                    if q.answer == "does_not_follow" else 0,
                    templates[q.candidate.template], question_shape(q))
        add(min(available, key=rank_extra))
    return chosen


def select_exam_questions(pool, settings):
    """Keep basic coverage and offset its answer imbalance in equational items."""
    rng = Random(settings.seed)
    ordered = [q for q in pool if meets_difficulty_threshold(q, settings)]
    rng.shuffle(ordered)
    chosen = _select_basic_questions(ordered, settings)
    basic_imbalance = sum(1 if q.answer == "follows" else -1 for q in chosen)
    for category in SUBJECTS:
        if category == "basic":
            continue
        if category == "axiom_ablation":
            chosen.extend(_select_ablation_questions(ordered, settings))
        else:
            chosen.extend(_select_subject_questions(
                ordered, category, settings,
                imbalance=-basic_imbalance if category == "equational" else 0))
    rng.shuffle(chosen)
    return tuple(chosen)
