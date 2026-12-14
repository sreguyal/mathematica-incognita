"""Separate, offline theory-bootstrap intervals for saved rank-frequency profiles.

Run with ``python -m equational.experiments_diversity.rank_frequency_bootstrap
REPORT --output NEW_DIRECTORY``. Existing reports and plots are not modified.
"""

import argparse
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from equational.experiments_diversity.analysis import write_csv
from equational.experiments_diversity.rank_frequency import _label


def theory_bootstrap(report, *, resamples=10000, seed=0):
    """Bootstrap the equal-theory mean, keeping each recorded run pool intact.

    The target is the mean empirical profile at the recorded exploration effort
    across theories. This does not estimate the unseen request distribution or
    isolate stochastic variation from rerunning the same fixed theories.

    Enumerate ordered resamples when their number fits within ``resamples``;
    otherwise sample multinomial theory weights. One weight matrix is shared by
    all models in a condition. Percentile limits are pointwise, not simultaneous.
    Exact enumeration removes Monte Carlo error, not confidence-coverage error.
    """
    if type(resamples) is not int or resamples < 1:
        raise ValueError("resamples must be a positive integer")
    conditions, cells_seen = defaultdict(list), set()
    for cell in report["call_rank_cells"]:
        key = cell["profile_condition_id"], cell["theory_id"], cell["model"]
        if key in cells_seen:
            raise ValueError("multiple original conditions map to the same theory/model/profile")
        cells_seen.add(key)
        if cell["included_in_mean"]:
            conditions[cell["profile_condition_id"]].append(cell)
    if not conditions:
        raise ValueError("no shared nonempty theory profiles to bootstrap")

    ranked = defaultdict(list)
    for row in report["call_rank_frequency"]:
        ranked[row["profile_condition_id"], row["theory_id"], row["model"]].append(row)
    saved_means = {(row["profile_condition_id"], row["model"], row["rank"]): row["mean_proportion"]
                   for row in report["call_rank_mean"]}
    rng, metadata, intervals = np.random.default_rng(seed), [], []
    for condition, cells in sorted(conditions.items()):
        theories = sorted({cell["theory_id"] for cell in cells})
        models = list(dict.fromkeys(cell["model"] for cell in cells))
        n = len(theories)
        if n < 2:
            raise ValueError("theory-bootstrap intervals require at least two shared theories")
        if len(cells) != n * len(models):
            raise ValueError("every model must have the same included theories")
        last_rank = max(cell["unique_calls"] for cell in cells)
        curves = np.zeros((n, len(models), last_rank))
        for cell in cells:
            rows = sorted(ranked[condition, cell["theory_id"], cell["model"]], key=lambda row: row["rank"])
            if (cell["counted_calls"] <= 0 or len(rows) != cell["unique_calls"]
                    or [row["rank"] for row in rows] != list(range(1, len(rows) + 1))
                    or any(row["condition_id"] != cell["condition_id"] for row in rows)):
                raise ValueError("inconsistent per-theory rank-frequency data")
            values = np.asarray([row["proportion"] for row in rows])
            if (not np.all(np.isfinite(values)) or np.any(values <= 0)
                    or not np.isclose(values.sum(), 1) or np.any(np.diff(values) > 1e-12)):
                raise ValueError("each included profile must be a normalized descending distribution")
            curves[theories.index(cell["theory_id"]), models.index(cell["model"]), :len(rows)] = values

        exact = n ** n <= resamples
        if exact:
            # Ordered draws are equally likely. Unique multisets are not.
            weights = np.asarray([np.bincount(draw, minlength=n)
                                  for draw in product(range(n), repeat=n)], dtype=float)
        else:
            weights = rng.multinomial(n, np.full(n, 1 / n), size=resamples)
        samples = (weights / n) @ curves.reshape(n, -1)
        lower, upper = np.quantile(samples, [.025, .975], axis=0).reshape(2, len(models), last_rank)
        observed = curves.mean(axis=0)
        metadata.append({"profile_condition_id": condition, "theory_ids": theories, "models": models,
                         "theories": n, "runs_per_cell": sorted({cell["runs"] for cell in cells}),
                         "resampling_unit": "theory", "paired_across_models": True,
                         "method": "exhaustive" if exact else "monte_carlo",
                         "resamples": len(weights), "seed": None if exact else seed,
                         "confidence_level": .95, "interval_type": "pointwise_percentile",
                         "quantile_method": "linear"})
        for model_index, model in enumerate(models):
            for index in range(last_rank):
                original = saved_means.get((condition, model, index + 1))
                if original is None or not np.isclose(original, observed[model_index, index], atol=1e-12, rtol=0):
                    raise ValueError("saved mean disagrees with the equal average of theory profiles")
                intervals.append({"profile_condition_id": condition, "model": model, "rank": index + 1,
                                  "theories": n, "mean_proportion": original,
                                  "lower_95": float(lower[model_index, index]),
                                  "upper_95": float(upper[model_index, index])})
    return {"format_version": 1, "conditions": metadata, "call_rank_bootstrap": intervals}


def bootstrap_figures(report, output):
    """Draw existing mean curves with separate theory-bootstrap shading."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    colors = ["#2457a7", "#ae6532", "#24856d", "#8363ac"]
    paths = {}
    for number, condition in enumerate(report["conditions"], 1):
        identifier = condition["profile_condition_id"]
        rows = [row for row in report["call_rank_bootstrap"] if row["profile_condition_id"] == identifier]
        figure = Figure(figsize=(10.5, 4.5))
        FigureCanvasAgg(figure)
        axis = figure.subplots()
        figure.subplots_adjust(left=.12, right=.975, top=.97, bottom=.17)
        for index, model in enumerate(condition["models"]):
            points = [row for row in rows if row["model"] == model]
            ranks = [row["rank"] for row in points]
            color = colors[index % len(colors)]
            axis.fill_between(ranks, [row["lower_95"] for row in points],
                              [row["upper_95"] for row in points], color=color, alpha=.18, linewidth=0)
            axis.plot(ranks, [row["mean_proportion"] for row in points],
                      color=color, linewidth=2, label=_label(model))
        axis.set(xlabel="Query rank",
                 ylabel="Mean share of counted\nchecker queries", ylim=(0, None),
                 xlim=(1, max(2, max(row["rank"] for row in rows))))
        axis.xaxis.label.set_size(14)
        axis.yaxis.label.set_size(14)
        axis.tick_params(axis="both", labelsize=12)
        axis.yaxis.set_major_formatter(PercentFormatter(xmax=1))
        axis.xaxis.set_major_locator(MaxNLocator(integer=True))
        axis.grid(alpha=.2)
        axis.legend(frameon=False, loc="upper right", fontsize=14)
        stem = f"call_rank_bootstrap_C{number:02d}"
        for suffix in ("png", "pdf"):
            figure.savefig(Path(output) / f"{stem}.{suffix}", dpi=180)
        paths[identifier] = f"{stem}.png"
    return paths


def write_bootstrap(source, *, output, resamples=10000, seed=0):
    """Read an existing rank report and write only to a fresh directory."""
    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError("bootstrap output directory must be new")
    content = source.read_bytes()
    result = theory_bootstrap(json.loads(content), resamples=resamples, seed=seed)
    result.update(source_report=str(source.resolve()), source_sha256=sha256(content).hexdigest())
    output.mkdir(parents=True, exist_ok=False)
    (output / "bootstrap.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    rows = result["call_rank_bootstrap"]
    write_csv(output / "call_rank_bootstrap.csv", rows, tuple(rows[0]))
    paths = bootstrap_figures(result, output)
    lines = ["# Theory-bootstrap rank-frequency intervals", "",
             "The lines reproduce the original equal-theory mean profiles. The shading gives approximate "
             "95% pointwise percentile intervals for the mean empirical profile across theories at the recorded "
             "exploration effort. Each resampled theory retains its complete recorded run pools; theory "
             "selections are paired across models. Missing ranks contribute zero. Individual calls and runs "
             "are not resampled.", "",
             "These intervals are exploratory with few theories. They do not give simultaneous 95% coverage "
             "of the whole curve, estimate the unseen request distribution, or isolate uncertainty from "
             "rerunning the same fixed theories. Exact enumeration removes simulation error but does not "
             "make the confidence coverage exact. Overlapping model bands are not a test of their difference.", "",
             "The source file and its SHA-256 are recorded in `bootstrap.json`; bounds are in "
             "`call_rank_bootstrap.csv`.", ""]
    for condition in result["conditions"]:
        lines.extend((f"## Condition `{condition['profile_condition_id']}`", "",
                      f"{condition['theories']} shared theories; {condition['resamples']:,} "
                      f"{condition['method']} bootstrap selections; linear percentile interpolation.", "",
                      f"![Rank-frequency with theory-bootstrap intervals]({paths[condition['profile_condition_id']]})", ""))
    (output / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description="Offline theory-bootstrap bands for a saved rank-frequency report.")
    parser.add_argument("report", help="JSON containing call_rank_cells, call_rank_frequency, and call_rank_mean")
    parser.add_argument("--output", required=True, help="New directory for separate bootstrap plots and tables")
    parser.add_argument("--resamples", type=int, default=10000, help="Enumerate all ordered draws if they fit; otherwise sample this many")
    parser.add_argument("--seed", type=int, default=0, help="Random seed when enumeration is too large")
    args = parser.parse_args(argv)
    try:
        result = write_bootstrap(args.report, output=args.output, resamples=args.resamples, seed=args.seed)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(f"Saved bootstrap plots for {len(result['conditions'])} condition(s) to {args.output}")


if __name__ == "__main__":
    main()
