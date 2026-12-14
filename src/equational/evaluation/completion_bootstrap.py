"""Separate paired theory-bootstrap plot; no changes to default plotting.

Run with: python -m equational.evaluation.completion_bootstrap RUN.json ... --output NEW_DIR
Repeat-averaged whole theory curves are resampled together across conditions.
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


def paired_intervals(baseline, guided, weights):
    """Return mean/lower/upper for both curves and their paired difference.

    Inputs are theory x threshold arrays; weights are bootstrap x theory.
    Process thresholds in chunks to bound memory without changing the draws.
    """
    panels = (baseline, guided, guided - baseline)
    results = []
    for panel in panels:
        bounds = []
        for start in range(0, panel.shape[1], 256):
            samples = weights @ panel[:, start:start+256]
            bounds.append(np.quantile(samples, [.025, .975], axis=0))
        lower, upper = np.concatenate(bounds, axis=1)
        results.append((panel.mean(axis=0), lower, upper))
    return results


def write_bootstrap_plot(paths, *, output, resamples=10000, seed=0):
    import matplotlib.pyplot as plt

    paths = [Path(p) for p in paths]
    runs = load_runs(paths)
    if resamples < 2:
        raise ValueError("at least two bootstrap resamples required")
    models = sorted({r.model for r in runs}, key=lambda m: (MODEL_ORDER.get(m, len(MODEL_ORDER)), m))
    theories = sorted({r.theory_id for r in runs})
    if len(theories) < 2:
        raise ValueError("theory bootstrap requires at least two theories")
    groups = defaultdict(list)
    for run in runs:
        groups[run.model, run.theory_id, run.condition].append(run)
    if any(not groups[m, t, c] for m in models for t in theories for c in COLORS):
        raise ValueError("every model/theory needs baseline and guided runs")
    # Multinomial counts are equivalent to drawing T theories with replacement.
    # One weight matrix preserves pairing across conditions, models, thresholds.
    rng = np.random.default_rng(seed)
    weights = rng.multinomial(len(theories), np.full(len(theories), 1/len(theories)),
                              size=resamples) / len(theories)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(models), squeeze=False,
                                 figsize=(5.5*len(models), 5.8), sharey=True)
        fig.subplots_adjust(left=.08, right=.98, top=.77, bottom=.25, wspace=.16)
        for ax, model in zip(axes[0], models):
            selected = [r for r in runs if r.model == model]
            xs = curve_grid(selected)
            panels = [np.array([np.mean([completion_curve(r, xs) for r in groups[model, t, c]],
                                        axis=0) for t in theories]) for c in COLORS]
            intervals = paired_intervals(*panels, weights)
            _axes_style(ax, selected[0].cap)
            for condition, (average, lower, upper) in zip((*COLORS, "gain"), intervals):
                rows.extend(dict(model=model, condition=condition, threshold=x,
                                 mean=y, lower_95=lo, upper_95=hi)
                            for x, y, lo, hi in zip(xs, average, lower, upper))
                if condition == "gain":
                    continue
                ax.fill_between(xs, 100*lower, 100*upper, step="post",
                                color=COLORS[condition], alpha=.2, linewidth=0)
                ax.step(xs, 100*average, where="post", color=COLORS[condition], lw=2.3)
            ax.set_title(model.split('/')[-1])
        fig.suptitle("Correct answers by completion-token threshold", fontsize=17, y=.98)
        fig.text(.5, .9, f"{len(theories)} theories, equally weighted · Shading: pointwise 95% bootstrap confidence intervals",
                 ha="center", fontsize=10)
        fig.supxlabel("Completion-token threshold per question", y=.16)
        fig.supylabel("Mean fraction correct across theories", x=.01)
        fig.legend(handles=_legend(runs), loc="lower center", ncol=2, frameon=False,
                   bbox_to_anchor=(.5, .065))
        fig.text(.08, .02, f"{resamples:,} paired theory resamples; repeats averaged within each theory. Bands describe mean uncertainty, not run-to-run spread.", fontsize=9)
        try:
            for suffix in ("png", "pdf"):
                fig.savefig(output/f"equal-theories-bootstrap-95.{suffix}", dpi=190,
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
        models=models, theories=theories, runs=len(runs), resamples=resamples, seed=seed,
        method="paired theory-level percentile bootstrap; 2.5th/97.5th percentiles; pointwise",
        resampling="shared theory draws across conditions, models and thresholds; no within-theory resampling",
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
    print(write_bootstrap_plot(args.runs, output=args.output, resamples=args.resamples, seed=args.seed))
