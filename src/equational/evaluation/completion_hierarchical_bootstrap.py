"""Hierarchical-bootstrap equal-theory plotting, shared by the main pipeline.

Run with: python -m equational.evaluation.completion_hierarchical_bootstrap RUN.json ... --output NEW_DIR
Theories are paired across conditions; whole runs are resampled within theories.
Bands are pointwise percentile intervals, not simultaneous bands or run spread.
"""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from equational.evaluation.completion_curves import (
    COLORS, MODEL_ORDER, STYLE, _axes_style, _legend,
    completion_curve, curve_grid, load_runs,
)
from equational.persistence import write_json


def run_weights(theory_counts, repeat_counts, rng):
    """Resample runs independently for each occurrence of a sampled theory.

    If a theory occurs k times and has r runs, aggregating k independent
    size-r multinomial draws equals one size-(k*r) multinomial draw. Dividing
    by r and the number of theories preserves equal theory weights.
    """
    total = theory_counts.sum(axis=1, keepdims=True)
    return np.concatenate([
        rng.multinomial(theory_counts[:, i]*r, np.full(r, 1/r)) / (r*total)
        for i, r in enumerate(repeat_counts)], axis=1)


def hierarchical_intervals(baseline, guided, theory_counts, rng):
    """Bootstrap the available conditions and compute gain when both exist."""
    # Each panel contains one run-by-threshold array per theory.
    conditions = [panels for panels in (baseline, guided) if panels is not None]
    paired = len(conditions) == 2
    weights = [run_weights(theory_counts, [len(p) for p in panels], rng)
               for panels in conditions]
    flat = [np.concatenate(panels, axis=0) for panels in conditions]
    averages = [np.mean([p.mean(axis=0) for p in panels], axis=0)
                for panels in conditions]
    if paired:
        averages.append(averages[1]-averages[0])
    bounds = [[] for _ in averages]
    for start in range(0, flat[0].shape[1], 256):
        samples = [w @ p[:, start:start+256] for w, p in zip(weights, flat)]
        if paired:
            samples.append(samples[1]-samples[0])
        for result, sample in zip(bounds, samples):
            result.append(np.quantile(sample, [.025, .975], axis=0))
    return [(average, *np.concatenate(bound, axis=1))
            for average, bound in zip(averages, bounds)]


def plot_hierarchical(runs, *, resamples=10000, seed=0):
    """Return the equal-theory figure and pointwise intervals for CSV export."""
    import matplotlib.pyplot as plt

    if resamples < 2:
        raise ValueError("at least two bootstrap resamples required")
    models = sorted({r.model for r in runs}, key=lambda m: (MODEL_ORDER.get(m, len(MODEL_ORDER)), m))
    theories = sorted({r.theory_id for r in runs})
    if not theories:
        raise ValueError("bootstrap requires nonempty runs")
    groups = defaultdict(list)
    conditions = defaultdict(set)
    for run in runs:
        groups[run.model, run.theory_id, run.condition].append(run)
        conditions[run.model].add(run.condition)
    if any((model, theory, condition) not in groups
           for model, available in conditions.items() for condition in available for theory in theories):
        raise ValueError("each plotted model and condition needs runs for all theories")
    # Multinomial counts are equivalent to drawing T theories with replacement.
    # Shared theory counts preserve pairing across conditions, models, thresholds.
    rng = np.random.default_rng(seed)
    theory_counts = rng.multinomial(len(theories), np.full(len(theories), 1/len(theories)),
                              size=resamples)
    rows = []
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), squeeze=False,
                                 figsize=(5.5*len(models), 4.8), sharey=True)
        fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.25, wspace=.16)
        for ax, model in zip(axes[0], models):
            selected = [r for r in runs if r.model == model]
            xs = curve_grid(selected)
            panels = {c: [np.array([completion_curve(r, xs) for r in groups[model, t, c]])
                          for t in theories] for c in COLORS if c in conditions[model]}
            intervals = hierarchical_intervals(panels.get("baseline"), panels.get("guided"), theory_counts, rng)
            series = (*panels, "gain") if len(panels) == 2 else tuple(panels)
            _axes_style(ax, selected[0].cap)
            for condition, (average, lower, upper) in zip(series, intervals):
                rows.extend(dict(model=model, condition=condition, threshold=x,
                                 mean=y, lower_95=lo, upper_95=hi)
                            for x, y, lo, hi in zip(xs, average, lower, upper))
                if condition == "gain":
                    continue
                ax.fill_between(xs, 100*lower, 100*upper, step="post",
                                color=COLORS[condition], alpha=.2, linewidth=0)
                ax.step(xs, 100*average, where="post", color=COLORS[condition], lw=2.3)
            ax.set_title(model.split('/')[-1], fontsize=14)
        fig.supxlabel("Token threshold per question", y=.14, fontsize=14)
        fig.supylabel("Mean fraction correct across theories", x=.01, fontsize=14)
        handles = _legend(runs)
        for handle in handles:
            if handle.get_label() == "Own-model guide":
                handle.set_label("Exploration-guided")
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, .015), fontsize=14)
    return fig, rows


def write_hierarchical_plot(paths, *, output, resamples=10000, seed=0):
    import matplotlib.pyplot as plt

    paths = [Path(p) for p in paths]
    runs = load_runs(paths)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    fig, rows = plot_hierarchical(runs, resamples=resamples, seed=seed)
    try:
        for suffix in ("png", "pdf"):
            fig.savefig(output/f"equal-theories-hierarchical-bootstrap-95.{suffix}", dpi=190,
                        facecolor="white", bbox_inches="tight")
    finally:
        plt.close(fig)
    with (output/"bootstrap-intervals.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/"provenance.json", dict(
        sources=[dict(path=str(p.resolve()), sha256=sha256(p.read_bytes()).hexdigest()) for p in paths],
        plot_module=dict(path=str(Path(__file__).resolve()), sha256=sha256(Path(__file__).read_bytes()).hexdigest()),
        models=sorted({r.model for r in runs}), theories=sorted({r.theory_id for r in runs}),
        runs=len(runs), resamples=resamples, seed=seed,
        method="hierarchical theory/run percentile bootstrap; 2.5th/97.5th percentiles; pointwise",
        resampling="shared theory draws across conditions and models; independent run draws within each sampled theory occurrence and condition; whole curves retained",
        weighting="equal repeats within theory, then equal theories",
        scoring="original correctness and initial completion tokens; all exam questions in denominator",
        csv_units="fractions; gain is guided minus baseline"))
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    print(write_hierarchical_plot(args.runs, output=args.output, resamples=args.resamples, seed=args.seed))
