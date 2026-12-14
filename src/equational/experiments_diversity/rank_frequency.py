"""Rank-frequency profiles of normalized checker requests across recorded runs."""

from collections import Counter, defaultdict
from statistics import mean

from equational.persistence import digest


def profile_condition_id(condition, prompt, theory):
    """Match instructions and settings across theories using the saved prompt."""
    # Keep an ambiguous or absent theory block verbatim rather than broadening
    # the match to prompts whose shared instructions cannot be established.
    template = prompt.replace(theory, "<THEORY>", 1) if theory and prompt.count(theory) == 1 else prompt
    return digest({**{key: value for key, value in condition.items() if key != "prompt_sha256"},
                   "prompt_template": template})


def rank_frequency(runs, queries):
    """Count occurrences, normalize within cells, then average theories equally.

    Request identity includes the tool and submitted table. Repeated requests in
    the same run count repeatedly. Missing ranks contribute zero. Conditions are
    kept separate, and model averages use the shared theories with counted calls
    for every model; empty or unmatched cells remain in the cell-level output.
    """
    groups, scope_by_run = defaultdict(list), {}
    for run in runs:
        scope = run["theory_id"], run["condition_id"], run["model"]
        groups[scope].append(run)
        scope_by_run[run["run_id"]] = scope
    counts, submissions = defaultdict(Counter), Counter()
    for query in queries:
        scope = scope_by_run[query["run_id"]]
        submissions[scope] += 1
        if query["request_key"]:
            counts[scope][query["request_key"]] += 1

    cells, ranked, averaged, profiles = [], [], [], {}
    conditions = defaultdict(list)
    for scope, members in groups.items():
        theory, condition, model = scope
        common = {"theory_id": theory, "theory_name": members[0].get("theory_name", theory),
                  "condition_id": condition, "model": model,
                  "profile_condition_id": members[0].get("profile_condition_id", condition)}
        ordered = sorted(counts[scope].items(), key=lambda item: (-item[1], item[0]))
        total = sum(counts[scope].values())
        cell = {**common, "runs": len(members), "submissions": submissions[scope],
                "counted_calls": total, "excluded_calls": submissions[scope] - total,
                "unique_calls": len(ordered), "included_in_mean": False}
        cells.append(cell)
        conditions[common["profile_condition_id"]].append(cell)
        profiles[scope] = [count / total for _, count in ordered]
        ranked.extend({**common, "rank": rank, "request_key": key,
                       "occurrences": count, "proportion": count / total}
                      for rank, (key, count) in enumerate(ordered, 1))

    for condition, members in conditions.items():
        models = list(dict.fromkeys(cell["model"] for cell in members))
        shared = set.intersection(*({cell["theory_id"] for cell in members
                                    if cell["model"] == model and cell["counted_calls"]}
                                   for model in models))
        for cell in members:
            cell["included_in_mean"] = cell["theory_id"] in shared
        if not shared:
            continue
        theories = sorted(shared)
        last_rank = max(cell["unique_calls"] for cell in members if cell["included_in_mean"])
        for model in models:
            selected = {cell["theory_id"]: cell for cell in members if cell["model"] == model}
            curves = [profiles[theory, selected[theory]["condition_id"], model] for theory in theories]
            for index in range(last_rank):
                averaged.append({"profile_condition_id": condition, "model": model, "rank": index + 1,
                                 "theories": len(theories),
                                 "mean_proportion": mean(curve[index] if index < len(curve) else 0
                                                         for curve in curves)})
    return {"call_rank_cells": cells, "call_rank_frequency": ranked, "call_rank_mean": averaged}


def _label(model):
    return {"openai/gpt-5.6-sol": "GPT-5.6 Sol", "anthropic/claude-sonnet-5": "Sonnet 5",
            "z-ai/glm-5.3": "GLM-5.3"}.get(model, model.rsplit("/", 1)[-1])


def rank_frequency_figures(report, output):
    """Write the mean normalized profile and raw per-theory frequency panels."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    conditions = defaultdict(list)
    for cell in report["call_rank_cells"]:
        conditions[cell["profile_condition_id"]].append(cell)
    paths = {}
    colors = ["#2457a7", "#ae6532", "#24856d", "#8363ac"]
    for number, (condition, cells) in enumerate(conditions.items(), 1):
        models = list(dict.fromkeys(cell["model"] for cell in cells))
        means = [row for row in report["call_rank_mean"] if row["profile_condition_id"] == condition]
        ranks = [row for row in report["call_rank_frequency"] if row["profile_condition_id"] == condition]
        paths[condition] = {}
        if means:
            selected = [cell for cell in cells if cell["included_in_mean"]]
            run_counts = {cell["runs"] for cell in selected}
            run_text = f"{next(iter(run_counts))} runs" if len(run_counts) == 1 else "All recorded runs"
            figure = Figure(figsize=(9.5, 5.8))
            FigureCanvasAgg(figure)
            axis = figure.subplots()
            figure.subplots_adjust(left=.10, right=.97, top=.83, bottom=.23)
            for index, model in enumerate(models):
                rows = [row for row in means if row["model"] == model]
                unique = mean(cell["unique_calls"] for cell in selected if cell["model"] == model)
                axis.plot([row["rank"] for row in rows], [row["mean_proportion"] for row in rows],
                          color=colors[index % len(colors)], linewidth=2,
                          label=f"{_label(model)} · {unique:.1f} unique queries/theory")
            axis.set(xlabel="Query rank",
                     ylabel="Mean share of counted checker queries", ylim=(0, None),
                     xlim=(1, max(2, max(row["rank"] for row in means))))
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.2)
            axis.legend(frameon=False, loc="upper right")
            axis.set_title(f"Equal average across {means[0]['theories']} shared theories · "
                           f"{run_text} combined per model/theory", fontsize=11, pad=12)
            figure.suptitle("Checker-query rank-frequency", fontsize=18, y=.96)
            figure.text(.5, .035,
                        "Normalize within each theory/model, then average theories equally; missing ranks count as zero.\n"
                        "Ranks compare frequency, not query identity. Repeated and unresolved queries count.\n"
                        "Malformed and over-quota requests are excluded.",
                        ha="center", va="bottom", fontsize=9, color="#444444")
            stem = f"call_rank_mean_C{number:02d}"
            for suffix in ("png", "pdf"):
                figure.savefig(output / f"{stem}.{suffix}", dpi=180)
            paths[condition]["mean"] = f"{stem}.png"

        if not ranks:
            continue
        theories = list(dict.fromkeys(cell["theory_id"] for cell in cells))
        columns = min(3, len(theories))
        height = (len(theories) + columns - 1) // columns
        figure = Figure(figsize=(4.3 * columns, 3.2 * height + .8), constrained_layout=True)
        FigureCanvasAgg(figure)
        axes = figure.subplots(height, columns, squeeze=False).flat
        for axis, theory in zip(axes, theories):
            members = [cell for cell in cells if cell["theory_id"] == theory]
            for index, model in enumerate(models):
                rows = [row for row in ranks if row["theory_id"] == theory and row["model"] == model]
                if rows:
                    axis.plot([row["rank"] for row in rows], [row["occurrences"] for row in rows],
                              color=colors[index % len(colors)], linewidth=1.8, label=_label(model))
            axis.set(title=members[0]["theory_name"].replace("pair-", "theory-", 1), xlabel="Query rank",
                     ylabel="Number of occurrences", ylim=(0, None))
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))
            axis.yaxis.set_major_locator(MaxNLocator(integer=True))
            axis.grid(alpha=.2)
            if axis.lines:
                axis.legend(frameon=False, fontsize=9)
        for axis in list(figure.axes)[len(theories):]:
            axis.set_visible(False)
        figure.suptitle("Checker-query frequencies across all recorded runs\n"
                       "Each theory/model is ranked separately; repeated queries count", fontsize=14)
        stem = f"call_rank_theories_C{number:02d}"
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{stem}.{suffix}", dpi=180)
        paths[condition]["theories"] = f"{stem}.png"
    return paths


def rank_frequency_markdown(report, paths):
    lines = ["## Checker-call rank-frequency", "",
             "Calls are pooled across all saved runs within each theory/model, including partial runs. "
             "Each normalized request is ranked by its number of occurrences; repeated calls within a run "
             "count repeatedly. Unresolved requests and well-formed invalid countermodel attempts count. "
             "Malformed and over-quota requests are excluded from both counts and normalization.", "",
             "The compact plot first divides each rank's count by the counted calls in its theory/model cell, "
             "then averages theories equally. Missing ranks contribute zero. Models use the same shared "
             "theories with nonempty counted-call distributions; empty or unmatched cells remain in "
             "`call_rank_cells.csv` and the per-theory output. Cross-theory grouping matches the saved "
             "prompt with only the theory block replaced, plus budgets, reasoning and checker settings. "
             "Rank alignment compares concentration and distribution shape, not shared mathematical content. "
             "The curves are descriptive; no confidence intervals are inferred from this small set of theories.", ""]
    for condition, figures in paths.items():
        lines.extend((f"### Condition `{condition}`", ""))
        cells = [cell for cell in report["call_rank_cells"] if cell["profile_condition_id"] == condition]
        excluded = sum(cell["excluded_calls"] for cell in cells)
        lines.extend((f"Counted {sum(cell['counted_calls'] for cell in cells):,} call occurrences; "
                      f"excluded {excluded:,} malformed or over-quota submissions.", ""))
        selected = [cell for cell in cells if cell["included_in_mean"]]
        if "mean" in figures:
            models = list(dict.fromkeys(cell["model"] for cell in selected))
            counts = [f"{_label(model)} **{mean(cell['unique_calls'] for cell in selected if cell['model'] == model):.1f}**"
                      for model in models]
            lines.extend(("Mean unique calls across all runs per theory: " + "; ".join(counts) + ".", "",
                          f"![Mean normalized call rank-frequency]({figures['mean']})", ""))
        else:
            lines.extend(("No shared theories have counted calls for every model; no mean profile is drawn.", ""))
        if "theories" in figures:
            lines.extend((f"![Call rank-frequency by theory]({figures['theories']})", ""))
    return lines
