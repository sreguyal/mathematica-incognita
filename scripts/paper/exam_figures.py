"""Shared exam plotting and hierarchical bootstrap for the paper cohorts."""

from collections import defaultdict

from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
import numpy as np

from equational.evaluation.completion_curves import RUN_STYLES, STYLE, _axes_style, completion_curve, curve_grid
from equational.evaluation.completion_hierarchical_bootstrap import run_weights

from common import MODELS, RESAMPLES, SEED
from plotting import plt


TRIAL_COLORS = {"baseline": "#53617B", "guided": "#435BD1"}
TRIAL_LABELS = {"baseline": "Baseline", "guided": "Explorer-guided"}
HATCHES = ("", "///", "\\" * 3, "---")
FILL_ALPHA = 0.045
HATCH_ALPHA = 0.4


def bootstrap_curves(runs, conditions):
    """Resample theories in common and whole trials independently within cells."""
    groups = defaultdict(list)
    for run in runs:
        groups[run.model, run.condition, run.theory_id].append(run)
    theories = sorted({run.theory_id for run in runs})
    n = len(theories)
    rng = np.random.default_rng(SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=RESAMPLES)

    for model in MODELS:
        thresholds = curve_grid([run for run in runs if run.model == model])
        for condition in conditions:
            panels = [
                np.array([completion_curve(run, thresholds) for run in groups[model, condition, theory]])
                for theory in theories
            ]
            if any(len(panel) != 3 for panel in panels):
                raise ValueError(f"Expected three trials per theory for {model}, {condition}")
            average = np.mean([panel.mean(axis=0) for panel in panels], axis=0)
            weights = run_weights(draws, [3] * n, rng)
            flat = np.concatenate(panels)
            lower, upper = np.concatenate([
                np.quantile(weights @ flat[:, start:start + 256], [0.025, 0.975], axis=0)
                for start in range(0, len(thresholds), 256)
            ], axis=1)
            for threshold, value, lo, hi in zip(thresholds, average, lower, upper):
                yield dict(model=model, condition=condition, threshold=threshold,
                           mean=float(value), lower_95=float(lo), upper_95=float(hi))


def plot_bootstrap(rows, labels, colors):
    panels = defaultdict(list)
    for row in rows:
        panels[row["model"], row["condition"]].append(row)
    with plt.rc_context({**STYLE, "hatch.linewidth": 0.45}):
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), sharey=True)
        fig.subplots_adjust(left=.08, right=.98, top=.90, bottom=.25, wspace=.16)
        for ax, model in zip(axes, MODELS):
            _axes_style(ax, 10_000)
            ax.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2.5k", "5k", "7.5k", "10k"])
            ax.set_yticks([0, 20, 40, 60, 80, 100])
            ax.set_title(model.split("/")[-1], fontsize=14)
            for (condition, color), hatch in zip(colors.items(), HATCHES):
                panel = panels[model, condition]
                xs = [row["threshold"] for row in panel]
                mean, lo, hi = (100 * np.array([row[key] for row in panel])
                                for key in ("mean", "lower_95", "upper_95"))
                band = ax.fill_between(xs, lo, hi, step="post", color=color,
                                       alpha=FILL_ALPHA, linewidth=0, zorder=1)
                if hatch:
                    for path in band.get_paths():
                        ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color,
                                               alpha=HATCH_ALPHA, hatch=hatch, linewidth=0, zorder=2))
                ax.step(xs, mean, where="post", color=color, lw=2.1, zorder=3)
        fig.supxlabel("Token threshold per question", y=.14, fontsize=14)
        fig.supylabel("Mean fraction correct across theories", x=.01, fontsize=14)
        handles = [
            (Patch(facecolor=color, edgecolor="none", alpha=FILL_ALPHA),
             Patch(facecolor="none", edgecolor=color, alpha=HATCH_ALPHA, hatch=hatch, linewidth=0),
             Line2D([], [], color=color, lw=2.1))
            for color, hatch in zip(colors.values(), HATCHES)
        ]
        fig.legend(handles, labels, handler_map={tuple: HandlerTuple(ndivide=1)},
                   loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .015), fontsize=13)
    return fig


def draw_trial_panels(axes, runs):
    """Draw one individual-trial panel per theory and examiner."""
    groups = defaultdict(list)
    for run in runs:
        groups[run.theory, run.model].append(run)
    theories = sorted({run.theory for run in runs})
    for i, theory in enumerate(theories):
        for j, model in enumerate(MODELS):
            ax = axes[i, j]
            panel = groups[theory, model]
            xs = curve_grid(panel)
            for condition, color in TRIAL_COLORS.items():
                for index, run in enumerate(run for run in panel if run.condition == condition):
                    ax.step(xs, 100 * np.array(completion_curve(run, xs)), where="post",
                            color=color, linestyle=RUN_STYLES[index], lw=1.7)
            _axes_style(ax, panel[0].cap)
            ax.set_xticks([0, 2500, 5000, 7500, 10000], ["0", "2.5k", "5k", "7.5k", "10k"])
            ax.set_yticks([0, 50, 100])
            ax.set_title(model.split("/")[-1], fontsize=12, pad=17)
            ax.tick_params(labelsize=9, labelleft=j == 0)
            if j == 0:
                name = theory.replace("pair-", "theory-", 1)
                ax.text(0, 1.06, f"{name} · {len(panel[0].answers)} questions",
                        transform=ax.transAxes, fontsize=9, fontweight="bold")
                ax.set_ylabel("Correct answers /\nall questions", fontsize=10)


def trial_legend():
    handles = [Line2D([], [], color=color, lw=2, label=TRIAL_LABELS[condition])
               for condition, color in TRIAL_COLORS.items()]
    handles.extend(Line2D([], [], color="#303B51", lw=2, linestyle=style, label=f"Run {i}")
                   for i, style in enumerate(RUN_STYLES[:3], 1))
    return handles
