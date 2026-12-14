"""Reproduce Figure S4 and its threshold summaries."""

from collections import defaultdict

from common import MODELS, RESAMPLES, SEED, study_paths, write_csv
from exam_data import ExamData, trial_curves
from exam_figures import draw_trial_panels, trial_legend
from plotting import plt, save_figure

import numpy as np

from equational.evaluation.completion_curves import STYLE, completion_curve
from equational.evaluation.completion_hierarchical_bootstrap import hierarchical_intervals


THRESHOLDS = (2000, 5000, 10000)


def threshold_summary(runs):
    groups = defaultdict(list)
    for run in runs:
        groups[run.theory, run.model, run.condition].append(run)
    rng = np.random.default_rng(SEED)
    draws = np.ones((RESAMPLES, 1), dtype=int)
    for theory in sorted({run.theory for run in runs}):
        for model in MODELS:
            conditions = [groups[theory, model, condition] for condition in ("baseline", "guided")]
            panels = [[np.array([completion_curve(run, THRESHOLDS) for run in group])]
                      for group in conditions]
            intervals = hierarchical_intervals(*panels, draws, rng)
            for group, (average, lower, upper) in zip(conditions, intervals):
                for x, value, lo, hi in zip(THRESHOLDS, average, lower, upper):
                    yield dict(theory=theory, model=model, condition=group[0].condition, threshold=x,
                               mean=float(value), lower_95=float(lo), upper_95=float(hi),
                               trials=len(group), questions_per_trial=len(group[0].answers))


def main():
    data, output = study_paths(__doc__)
    runs = ExamData(data).runs("figure-s4")
    folder = output / "supplement" / "above-difficulty-cutoff"
    write_csv(folder / "completion-curves.csv", trial_curves(runs, extra_thresholds=THRESHOLDS))
    write_csv(folder / "threshold-intervals.csv", threshold_summary(runs))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 3, figsize=(13.5, 5.7), sharey=True)
        fig.subplots_adjust(left=.085, right=.995, top=.89, bottom=.21, hspace=.65, wspace=.16)
        draw_trial_panels(axes, runs)
        fig.supxlabel("Token threshold per question", y=.11)
        fig.legend(handles=trial_legend(), loc="lower center", ncol=5, frameon=False)
    save_figure(fig, folder / "figure.pdf")
    print(f"Figure S4 saved to {folder}")


if __name__ == "__main__":
    main()
