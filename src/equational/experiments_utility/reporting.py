"""Experiments — reporting."""

from __future__ import annotations

from statistics import mean

from equational.questions.question_objects import TRACKS


def report_markdown(report):
    def percent(value):
        return "—" if value is None else f"{value:.1%}"

    def points(value):
        return "—" if value is None else f"{100*value:+.1f}"

    lines = ["# Exploration evaluation", "", report["weighting"] + ".", "",
             report["failure_policy"] + "."]
    if report["baselines"]:
        lines.extend(("", "| Receiver | No-guide accuracy |", "|---|---:|"))
        for receiver, theories in report["baselines"].items():
            lines.append(f"| {receiver} | {mean(theories.values()):.1%} |")
    else:
        lines.extend(("", "No no-guide baseline was requested in this independent guided run."))
    lines.extend(("", "| Guide author | Receiver | Baseline | Assisted | Gain (pp) |", "|---|---|---:|---:|---:|"))
    for c in report["cells"]:
        lines.append(f"| {c['author']} ({c['condition']}) | {c['receiver']} | "
                     f"{percent(c['baseline_accuracy'])} | {percent(c['assisted_accuracy'])} | "
                     f"{points(c['gain'])} |")
    lines.extend(("", "Private evaluation tracks (not disclosed in answer prompts):", "",
                  "| Guide | Receiver | Track | Baseline | Assisted | Gain (pp) |",
                  "|---|---|---|---:|---:|---:|"))
    for receiver, profiles in report["baseline_profiles"].items():
        for track in TRACKS:
            accuracy = mean(p["tracks"][track]["accuracy"] for p in profiles.values())
            lines.append(f"| None | {receiver} | {track} | {accuracy:.1%} | — | — |")
    for c in report["cells"]:
        for track, values in c["tracks"].items():
            lines.append(f"| {c['author']} ({c['condition']}) | {c['receiver']} | {track} | "
                         f"{percent(values['baseline_accuracy'])} | "
                         f"{percent(values['assisted_accuracy'])} | {points(values['gain'])} |")
    lines.extend(("", report["track_interpretation"], "",
                  "Always answering either label scores 50% on these balanced banks.", "",
                  "| Guide | Receiver | Usable answers | Answered wrong | Truncations |",
                  "|---|---|---:|---:|---:|"))
    conditions = [("None", None, r, list(ps.values())) for r, ps in report["baseline_profiles"].items()]
    conditions += [(c["author"], c["condition"], c["receiver"], [t["assisted_profile"] for t in c["theories"]]) for c in report["cells"]]
    for author, condition, receiver, profiles in conditions:
        label = f"{author} ({condition})" if condition else author
        answers = sum(p["answers"] for p in profiles)
        completed = sum(p["statuses"].get("valid", 0) for p in profiles)
        wrong = sum(p["completed_wrong"] for p in profiles)
        truncated = sum(p["statuses"].get("truncated", 0) for p in profiles)
        lines.append(f"| {label} | {receiver} | {completed}/{answers} | {wrong} | {truncated} |")
    lines.extend(("", "Guide-author averages over assigned receivers:", "", "| Author | Assisted | Gain (pp) | Gain SE (pp) | Failed guides |",
                  "|---|---:|---:|---|---:|"))
    for row in report["rows"]:
        se = row["gain_standard_error"]
        rendered = "—" if se is None else f"{100*se:.1f}"
        lines.append(f"| {row['author']} ({row['condition']}) | "
                     f"{row['assisted_accuracy']:.1%} | {points(row['gain'])} | "
                     f"{rendered} | {row['guide_failures']} |")
    if report.get("usage_by_model"):
        lines.extend(("", "Provider-reported expenditure (missing usage is not assumed to be zero):", "",
                      "| Model | Stage | Attempts | Reported cost | Attempts missing cost |", "|---|---|---:|---:|---:|"))
        for model, stages in report["usage_by_model"].items():
            for stage, usage in stages.items():
                if usage["attempts"]:
                    lines.append(f"| {model} | {stage} | {usage['attempts']} | {usage['cost']['reported']:.6f} | {usage['cost']['missing']} |")
    if report.get("batches"):
        lines.extend(("", "Batch billing totals (overlap with per-request costs above; do not add twice):", "",
                      "| Batch | Model | Status | Reported cost |", "|---|---|---|---:|"))
        for batch in report["batches"]:
            cost = (batch["usage"] or {}).get("cost")
            rendered = "unknown" if cost is None else f"{cost:.6f}"
            lines.append(f"| {batch['id']} | {batch['model']} | {batch['status']} | {rendered} |")
    if audit := report.get("receiver_budget_audit"):
        mode = audit.get("mode", "paired_provider_usage").replace("_", " ")
        lines.extend(("", f"Receiver budget audit ({mode}): {audit['checked_answers']} answers checked; "
                      f"{audit['missing_usage']} missing usage; {len(audit['mismatches'])} mismatches. "
                      "A mismatch means the token-budget comparison is not verified; inspect report.json."))
    lines.extend(("", report["uncertainty"] + ".", "", "See report.json for family/label scores, own-model and same-family flags, failures, and token usage."))
    return "\n".join(lines) + "\n"
