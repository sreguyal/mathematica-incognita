"""Standalone figures derived exclusively from checker records and run metadata."""

from collections import Counter


def plot_groups(report, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    import numpy as np

    paths = {}
    for group in report["group_summary"]:
        group_id = group["group_id"]
        curves = [row for row in report["pooled_curve"] if row["group_id"] == group_id]
        statements = [row for row in report["statement_counts"] if row["group_id"] == group_id]
        runs = [run for run in report["runs"] if (run["theory_id"], run["condition_id"], run["model"]) ==
                (group["theory_id"], group["condition_id"], group["model"])]
        figure = Figure(figsize=(12, 9), constrained_layout=True)
        FigureCanvasAgg(figure)
        coverage, marginal, frequency, overlap = figure.subplots(2, 2).flat
        for metric, label, color in (("statements", "Investigated", "#2457a7"),
                                     ("resolved_statements", "Resolved", "#21805d"),
                                     ("proved_statements", "Proved", "#8363ac"),
                                     ("refuted_statements", "Refuted", "#bd651e")):
            rows = [row for row in curves if row["metric"] == metric]
            coverage.plot([r["pool_size"] for r in rows], [r["expected_distinct"] for r in rows],
                          label=label, color=color)
            if metric in {"statements", "resolved_statements"}:
                marginal.plot([r["pool_size"] for r in rows[1:]], [r["expected_added"] for r in rows[1:]],
                              label=label, color=color)
        coverage.set(title="Pooled statement coverage", xlabel="Explorations pooled", ylabel="Expected distinct statements")
        marginal.set(title="Contribution of the next exploration", xlabel="Exploration added", ylabel="Expected additional statements")
        for axis in (coverage, marginal):
            axis.legend(frameon=False)
            axis.set_ylim(bottom=0)
            axis.grid(alpha=.2)
        counts = Counter(row["run_count"] for row in statements)
        frequency.bar(range(1, len(runs) + 1), [counts[n] for n in range(1, len(runs) + 1)], color="#2457a7")
        frequency.set(title="How often is each statement investigated?", xlabel="Runs containing the statement",
                      ylabel="Distinct statements")
        positions = {run["run_id"]: i for i, run in enumerate(runs)}
        matrix = np.full((len(runs), len(runs)), np.nan)
        summaries = {row["run_id"]: row for row in report["run_summary"]}
        for run in runs:
            i = positions[run["run_id"]]
            if summaries[run["run_id"]]["unique_statements"]:
                matrix[i, i] = 1
        for row in report["overlap"]:
            if row["run_a"] in positions and row["run_b"] in positions and row["statements_jaccard"] is not None:
                i, j = positions[row["run_a"]], positions[row["run_b"]]
                matrix[i, j] = matrix[j, i] = row["statements_jaccard"]
        mesh = overlap.imshow(matrix, vmin=0, vmax=1, cmap="Blues")
        ticks = list(range(0, len(runs), max(1, len(runs) // 8)))
        labels = [runs[i]["run_id"] for i in ticks]
        overlap.set(title="Statement Jaccard overlap", xticks=ticks, yticks=ticks, xticklabels=labels, yticklabels=labels)
        figure.colorbar(mesh, ax=overlap, shrink=.8)
        figure.suptitle(f"{group['theory_name']} · {group['model']} · {len(runs)} explorations\n"
                       "Checker questions only; curves are exact averages over subsets of the observed runs", fontsize=12)
        stem = f"checker_summary_{group_id}"
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"{stem}.{suffix}", dpi=160)
        paths[group_id] = f"{stem}.png"
    return paths
