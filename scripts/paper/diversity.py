"""Reproduce Figure 4 from the submitted checker calls and cohort definitions."""

from collections import Counter, defaultdict

from common import MODELS, RESAMPLES, SEED, csv_rows, jsonl_rows, read_json, study_paths, write_csv
from plotting import plt, save_figure

from matplotlib.ticker import PercentFormatter
import numpy as np


RANK_COLORS = ("#2457a7", "#ae4632", "#24856d")


def tally(data):
    cohorts = read_json(data / "manifest.json")["diversity_cohorts"]
    sessions = {row["session_id"]: row for row in csv_rows(data / "diversity" / "sessions.csv")}
    ab = cohorts["figure-4ab"]["session_ids"]
    c = cohorts["figure-4c"]["session_ids"]
    sizes = Counter((sessions[sid]["theory"], sessions[sid]["model"]) for sid in ab)
    ab_set, c_set = set(ab), set(c)
    attempts = Counter()
    unique_requests = defaultdict(set)
    statements = defaultdict(Counter)
    for call in jsonl_rows(data / "diversity" / "checker-calls.jsonl"):
        sid = call["session_id"]
        session = sessions[sid]
        if sid in ab_set:
            key = session["theory"], session["model"]
            attempts[key] += 1
            if call["request_key"]:
                unique_requests[key].add(call["request_key"])
        if sid in c_set and call["valid_request"]:
            key = session["theory_id"], session["model"]
            statements[key][call["statement_key"]] += 1

    averages, unique = [], []
    for theory in dict.fromkeys(theory for theory, _ in sizes):
        for model in MODELS:
            runs = sizes[theory, model]
            cell = dict(theory=theory, model=model, runs=runs)
            total = attempts[theory, model]
            averages.append(dict(cell, total_submitted_calls=total, mean_submitted_calls=total / runs))
            unique.append(dict(cell, unique_requests_across_all_runs=len(unique_requests[theory, model])))

    theories = sorted({sessions[sid]["theory_id"] for sid in c})
    return averages, unique, theories, statements


def statement_ranks(theories, counts):
    """Build per-theory profiles and bootstrap whole theory profiles in common."""
    width = max(map(len, counts.values()))
    profiles = np.zeros((len(theories), len(MODELS), width))
    frequencies = []
    for i, theory in enumerate(theories):
        for j, model in enumerate(MODELS):
            cell = counts[theory, model]
            total = sum(cell.values())
            if not total:
                raise ValueError(f"No valid checker calls for {theory}, {model}")
            ranked = sorted(cell.items(), key=lambda item: (-item[1], item[0]))
            for rank, (statement, count) in enumerate(ranked, 1):
                proportion = count / total
                profiles[i, j, rank - 1] = proportion
                frequencies.append(dict(theory_id=theory, model=model, rank=rank,
                                        statement_key=statement, count=count,
                                        total_counted_calls=total, proportion=proportion))

    n = len(theories)
    rng = np.random.default_rng(SEED)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES) / n
    resampled = weights @ profiles.reshape(n, -1)
    lower, upper = np.quantile(resampled, [.025, .975], axis=0).reshape((2, len(MODELS), width))
    average = profiles.mean(axis=0)
    intervals = [dict(model=model, rank=i + 1, mean_proportion=float(value),
                      lower_95=float(lower[j, i]), upper_95=float(upper[j, i]))
                 for j, model in enumerate(MODELS) for i, value in enumerate(average[j])]
    return frequencies, intervals


def draw_heatmap(fig, ax, rows, key, label, maximum, digits):
    theories = list(dict.fromkeys(row["theory"] for row in rows))
    values = {(row["theory"], row["model"]): row[key] for row in rows}
    grid = np.array([[values[theory, model] for model in MODELS] for theory in theories])
    mesh = ax.imshow(grid, cmap="Blues", vmin=0, vmax=maximum, aspect="auto")
    ax.set_xticks(range(len(MODELS)), list(MODELS.values()))
    ax.set_yticks(range(len(theories)), [t.replace("pair-", "theory-", 1) for t in theories])
    ax.set_xlabel("Model")
    ax.tick_params(length=0, pad=5)
    for (i, j), value in np.ndenumerate(grid):
        ax.text(j, i, f"{value:.{digits}f}", ha="center", va="center",
                color="white" if value > .65 * maximum else "black")
    fig.colorbar(mesh, ax=ax, fraction=.05, pad=.04, label=label)


def plot(averages, unique, intervals):
    with plt.rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(12.2, 7.6))
        top = fig.add_gridspec(1, 2, left=.13, right=.95, bottom=.60, top=.96, wspace=.55)
        ax_a, ax_b = (fig.add_subplot(top[0, i]) for i in range(2))
        draw_heatmap(fig, ax_a, averages, "mean_submitted_calls", "Mean calls per run", 30, 1)
        draw_heatmap(fig, ax_b, unique, "unique_requests_across_all_runs",
                     "Unique calls across all 25 runs", 225, 0)
        ax_c = fig.add_axes([.22, .085, .67, .38])
        for (model, name), color in zip(MODELS.items(), RANK_COLORS):
            rows = [row for row in intervals if row["model"] == model]
            x, y, lo, hi = ([row[key] for row in rows]
                            for key in ("rank", "mean_proportion", "lower_95", "upper_95"))
            ax_c.fill_between(x, lo, hi, color=color, alpha=.18, linewidth=0)
            ax_c.plot(x, y, color=color, linewidth=1.6, label=name)
        ax_c.set(xlabel="Statement rank", ylabel="Mean share of counted\nchecker queries",
                 xlim=(1, max(row["rank"] for row in intervals)), ylim=(0, None))
        ax_c.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax_c.grid(alpha=.2)
        ax_c.legend(frameon=False)
        fig.text(.02, .90, "A", fontsize=18)
        fig.text(.49, .90, "B", fontsize=18)
        fig.text(.12, .43, "C", fontsize=18)
    return fig


def main():
    data, output = study_paths(__doc__)
    averages, unique, theories, counts = tally(data)
    frequencies, intervals = statement_ranks(theories, counts)
    folder = output / "diversity" / "figures"
    write_csv(folder / "checker-calls-heatmap.csv", averages)
    write_csv(folder / "unique-checker-calls-heatmap.csv", unique)
    write_csv(folder / "figure-4c-frequencies.csv", frequencies)
    write_csv(folder / "figure-4c-bootstrap-intervals.csv", intervals)
    save_figure(plot(averages, unique, intervals), folder / "figure-4.pdf")
    print(f"Figure 4 saved to {folder}")


if __name__ == "__main__":
    main()
