"""Reproduce Figures 2 and 3 and Tables 2 and 9."""

from collections import defaultdict
from statistics import mean

from common import MODELS, study_paths, write_csv
from exam_data import ExamData, trial_curves
from exam_figures import bootstrap_curves, draw_trial_panels, plot_bootstrap, trial_legend
from plotting import plt, save_figure

from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from equational.evaluation.completion_curves import STYLE
from equational.evaluation.completion_heatmaps import GAIN_COLORS, heatmap_data


CROSS_MODEL_COLORS = dict(zip(("baseline", *MODELS), ("#596575", "#26934B", "#E48320", "#8953B5")))
CROSS_MODEL_LABELS = ("Baseline", "GPT exploration", "Claude exploration", "GLM exploration")


def heatmap_rows(heatmap, names):
    gain = heatmap.gain
    for i, model in enumerate(heatmap.models):
        for j, theory in enumerate(heatmap.theories):
            for k, threshold in enumerate(heatmap.thresholds):
                yield dict(model=model, theory_id=theory, theory=names[theory],
                           threshold=int(threshold), baseline_pct=float(heatmap.baseline[i, j, k]),
                           own_guide_pct=float(heatmap.guided[i, j, k]), gain_pp=float(gain[i, j, k]))


def plot_figure_3(examples, heatmap, names):
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(13.5, 11.1))
        upper = fig.add_gridspec(2, 3, left=.15, right=.965, bottom=.64, top=.95,
                                wspace=.18, hspace=.7)
        axes = np.array([[fig.add_subplot(upper[i, j]) for j in range(3)] for i in range(2)])
        draw_trial_panels(axes, examples)
        axes[1, 1].set_xlabel("Token threshold per question")
        fig.legend(handles=trial_legend(), loc="lower center", ncol=5, frameon=False,
                   bbox_to_anchor=(.53, .57))

        lower = fig.add_gridspec(1, 4, left=.15, right=.94, bottom=.065, top=.535,
                                width_ratios=(1, 1, 1, .06), wspace=.23)
        cmap = LinearSegmentedColormap.from_list("exploration_gain", GAIN_COLORS)
        norm = TwoSlopeNorm(vmin=-70, vcenter=0, vmax=70)
        edges = np.arange(len(heatmap.theories) + 1) - .5
        labels = [names[theory].removeprefix("pair-") for theory in heatmap.theories]
        gain = heatmap.gain
        for i, model in enumerate(heatmap.models):
            ax = fig.add_subplot(lower[0, i])
            mesh = ax.pcolormesh(heatmap.bin_edges, edges, gain[i], cmap=cmap, norm=norm,
                                 shading="flat", linewidth=0, antialiased=False, rasterized=True)
            ax.set_ylim(edges[-1], edges[0])
            ax.set_yticks(range(len(labels)), labels if i == 0 else [""] * len(labels))
            ax.tick_params(axis="y", labelsize=9, length=2 if i == 0 else 0)
            ax.set_xticks(range(0, 10001, 2000), ["0", "2k", "4k", "6k", "8k", "10k"])
            ax.tick_params(axis="x", labelsize=9, length=2)
            ax.set_title(model.split("/")[-1], fontsize=13, pad=5)
            ax.hlines(edges[1:-1], 0, 10000, color="white", alpha=.72, linewidth=.4)
            ax.spines[:].set_visible(False)
            if i == 1:
                ax.set_xlabel("Token threshold per question")
        colorbar = fig.colorbar(mesh, cax=fig.add_subplot(lower[0, -1]),
                                ticks=[-70, -35, 0, 35, 70],
                                format=lambda value, _: f"{value:+.0f}" if value else "0")
        colorbar.outline.set_visible(False)
        colorbar.set_label("Guided minus baseline (pp)")
        fig.text(.02, .965, "A", fontsize=19)
        fig.text(.02, .51, "B", fontsize=19)
    return fig


def accuracy(answers, threshold):
    return sum(row["correct"] == "1" and int(row["completion_tokens"]) <= threshold
               for row in answers) / len(answers)


def exam_tables(exams, runs):
    values = defaultdict(lambda: defaultdict(list))
    for run in runs:
        answers = exams.predictions[run.run_id]
        condition = exams.trials[run.run_id]["condition"]
        subject_answers = defaultdict(list)
        for row in answers:
            subject_answers[row["subject"]].append(row)

        for label in ("follows", "does_not_follow"):
            eligible = [row for row in answers if row["truth"] == label]
            response_share = sum(
                row["status"] == "valid" and row["prediction"] == label
                and int(row["completion_tokens"]) <= 2000
                for row in answers
            ) / len(answers)
            for metric, value in (("accuracy", accuracy(eligible, 2000)),
                                  ("response_proportion", response_share)):
                key = "table-2", metric, label, 2000, run.model, condition
                values[key][run.theory_id].append(value)

        for subject, eligible in subject_answers.items():
            for threshold in (2000, 7500):
                key = "table-9", "accuracy", subject, threshold, run.model, condition
                values[key][run.theory_id].append(accuracy(eligible, threshold))

    tables = defaultdict(list)
    for key, per_theory in sorted(values.items()):
        table, metric, label, threshold, model, condition = key
        tables[table].append(dict(
            table=table, metric=metric, question_or_label=label, threshold=threshold,
            model=model, condition=condition, theories=len(per_theory),
            fraction=mean(mean(trials) for trials in per_theory.values()),
        ))
    return tables


def main():
    data, output = study_paths(__doc__)
    exams = ExamData(data)
    folder = output / "future-utility" / "figures"

    cross_model = exams.runs("figure-2")
    intervals = list(bootstrap_curves(cross_model, tuple(CROSS_MODEL_COLORS)))
    write_csv(folder / "figure-2" / "bootstrap-intervals.csv", intervals)
    save_figure(plot_bootstrap(intervals, CROSS_MODEL_LABELS, CROSS_MODEL_COLORS),
                folder / "figure-2" / "figure.pdf")

    own_guide = exams.runs("figure-3")
    examples = exams.runs("figure-3a")
    heatmap = heatmap_data(own_guide)
    names = {run.theory_id: run.theory for run in own_guide}
    write_csv(folder / "figure-3-heatmap.csv", heatmap_rows(heatmap, names))
    write_csv(folder / "figure-3-example-curves.csv", trial_curves(examples))
    save_figure(plot_figure_3(examples, heatmap, names), folder / "figure-3.pdf")

    for name, rows in exam_tables(exams, own_guide).items():
        write_csv(folder / f"{name}.csv", rows)
    print(f"Figures 2 and 3 and Tables 2 and 9 saved to {folder}")


if __name__ == "__main__":
    main()
