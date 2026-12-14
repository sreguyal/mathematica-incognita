"""Figure 2b/2c mockups from the same saved runs as the completion curves.

Each row is a theory and each column is a fixed-width completion-token bin.
Bin colors use cumulative performance at the upper threshold of the bin.
Colors show the mean across runs, with no uncertainty overlays or row scaling.
Use write_completion_heatmaps(paths, output=...) to save both figures and data.
"""

from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np

from equational.evaluation.completion_curves import STYLE, completion_curve, load_runs
from equational.persistence import write_json


MODEL_LABELS = {"openai/gpt-5.6-sol": "GPT-5.6 Sol", "anthropic/claude-sonnet-5": "Claude Sonnet 5",
                "z-ai/glm-5.3": "GLM-5.3"}
GAIN_COLORS = ("#D55E00", "#FAFAFA", "#0072B2")
ABSOLUTE_CMAP = "viridis"


@dataclass(frozen=True)
class HeatmapData:
    models: tuple[str, ...]
    theories: tuple[str, ...]
    theory_labels: tuple[str, ...]
    bin_tokens: int
    bin_edges: np.ndarray
    thresholds: np.ndarray
    # Arrays have axes: model, theory, threshold; values are percentages.
    baseline: np.ndarray
    guided: np.ndarray
    repetitions: dict

    @property
    def gain(self):
        return self.guided - self.baseline


def heatmap_data(runs, *, bin_tokens=400):
    """Average whole-run curves within each theory/condition at bin upper edges.

    The curve loader validates original answers, question panels, independent
    repetitions and budget compatibility. No averages across thresholds enter.
    """
    if not runs or len({r.cap for r in runs}) != 1:
        raise ValueError("heatmaps need nonempty runs with a common completion cap")
    if type(bin_tokens) is not int or bin_tokens < 1:
        raise ValueError("bin_tokens must be a positive integer")
    models = tuple(sorted({r.model for r in runs}, key=lambda m: (
        list(MODEL_LABELS).index(m) if m in MODEL_LABELS else len(MODEL_LABELS), m)))
    names = {r.theory_id: r.theory for r in runs}
    theories = tuple(sorted(names, key=lambda t: names[t]))
    bin_edges = np.append(np.arange(0, runs[0].cap, bin_tokens, dtype=int), runs[0].cap)
    thresholds = bin_edges[1:]
    groups = defaultdict(list)
    for run in runs:
        groups[run.model, run.theory_id, run.condition].append(run)
    values = {}
    for condition in ("baseline", "guided"):
        panel = []
        for model in models:
            rows = []
            for theory in theories:
                group = groups[model, theory, condition]
                if not group:
                    raise ValueError("each model/theory needs baseline and guided runs")
                rows.append(100*np.mean([completion_curve(r, thresholds) for r in group], axis=0))
            panel.append(rows)
        values[condition] = np.array(panel)
    labels = tuple(names[t].replace("pair-", "theory-", 1) for t in theories)
    return HeatmapData(models, theories, labels, bin_tokens, bin_edges, thresholds, values["baseline"], values["guided"],
                       {key: len(group) for key, group in groups.items()})


def _axes(ax, data, values, *, cmap, norm, show_theories, compact=False):
    from matplotlib.ticker import FuncFormatter
    # Each bin represents cumulative performance at its upper edge, including
    # the final completion cap. These are not within-bin completion frequencies.
    mesh = ax.pcolormesh(data.bin_edges, np.arange(len(data.theories)+1)-.5,
                         values, cmap=cmap, norm=norm, shading="flat",
                         linewidth=0, antialiased=False, rasterized=True)
    cap = data.thresholds[-1]
    ax.set_xlim(0, cap)
    ax.set_ylim(len(data.theories)-.5, -.5)
    ax.set_yticks(range(len(data.theories)), data.theory_labels)
    ax.tick_params(axis="y", left=False, labelleft=show_theories, pad=10, labelsize=12)
    ax.set_xticks(np.linspace(0, cap, 3 if compact else 6))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:g}k"))
    ax.tick_params(axis="x", colors="#46505F", labelsize=10)
    # Keep endpoint labels inside each panel so adjacent 10k/0 labels cannot collide.
    ticks = ax.get_xticklabels()
    ticks[0].set_ha("left")
    ticks[-1].set_ha("right")
    for boundary in np.arange(len(data.theories)-1)+.5:
        ax.axhline(boundary, color="white", linewidth=3)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return mesh


def _repeat_label(data):
    counts = set(data.repetitions.values())
    return (f"Mean of {next(iter(counts))} runs per condition" if len(counts) == 1
            else "Mean across runs within each theory and condition")


def plot_gain_heatmaps(data):
    """One panel per model; shared symmetric percentage-point color scale."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
    from matplotlib.ticker import FuncFormatter
    limit = max(10, 10*ceil(float(np.max(np.abs(data.gain)))/10))
    cmap = LinearSegmentedColormap.from_list("exploration_gain", GAIN_COLORS)
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, len(data.models), squeeze=False,
                                 figsize=(5*len(data.models)+1.5, max(3.5, 1.4+.30*len(data.theories))))
        fig.subplots_adjust(left=.11, right=.88, bottom=.115, top=.94, wspace=.22)
        for i, (ax, model) in enumerate(zip(axes[0], data.models)):
            mesh = _axes(ax, data, data.gain[i], cmap=cmap, norm=norm, show_theories=i == 0)
            ax.tick_params(axis="both", labelsize=14)
            ax.set_title(MODEL_LABELS.get(model, model.split('/')[-1]), pad=14, fontsize=20)
        cax = fig.add_axes([.91, .115, .013, .825])
        bar = fig.colorbar(mesh, cax=cax, ticks=[-limit, -limit/2, 0, limit/2, limit])
        bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:+g}"))
        bar.set_label("Guided minus baseline (pp)", fontsize=18, labelpad=10)
        bar.ax.tick_params(labelsize=14)
        bar.outline.set_visible(False)
        fig.supxlabel("Token threshold per question", y=.115-42/72/fig.get_figheight(), fontsize=18)
    return fig


def plot_absolute_heatmaps(data):
    """Adjacent baseline/guided panels for each model; one shared 0–100% scale."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.ticker import PercentFormatter
    norm = Normalize(vmin=0, vmax=100)
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(5.6*len(data.models)+1.7, max(3.5, 1.4+.38*len(data.theories))))
        outer = fig.add_gridspec(1, len(data.models), left=.10, right=.89, bottom=.115, top=.87, wspace=.19)
        for i, model in enumerate(data.models):
            inner = outer[i].subgridspec(1, 2, wspace=.10)
            axes = [fig.add_subplot(inner[j]) for j in range(2)]
            for j, (ax, condition, values) in enumerate(zip(axes, ("Baseline", "Guided"), (data.baseline, data.guided))):
                mesh = _axes(ax, data, values[i], cmap=ABSOLUTE_CMAP, norm=norm,
                             show_theories=i == j == 0, compact=True)
                ax.set_title(condition, fontsize=10, fontweight="normal", pad=8)
            left, right = axes[0].get_position().x0, axes[1].get_position().x1
            fig.text((left+right)/2, .95, MODEL_LABELS.get(model, model.split('/')[-1]),
                     ha="center", fontsize=18, fontweight="bold")
        cax = fig.add_axes([.92, .115, .012, .755])
        bar = fig.colorbar(mesh, cax=cax, ticks=np.arange(0,101,20))
        bar.ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        bar.set_label("Correct answers / all questions", fontsize=12, labelpad=10)
        bar.outline.set_visible(False)
        fig.supxlabel("Token threshold per question", y=.115-35/72/fig.get_figheight(), fontsize=14)
    return fig


def gain_summary_rows(data):
    """Theory-level gains after averaging repeats, at each plotted threshold."""
    rows = []
    for i, model in enumerate(data.models):
        for k, threshold in enumerate(data.thresholds):
            gains = data.gain[i, :, k]
            losses = sorted((j for j, gain in enumerate(gains) if gain < -1e-9),
                            key=lambda j: gains[j])[:3]
            rows.append(dict(model=model, threshold=int(threshold), theories=len(gains),
                             median_gain_pp=float(np.median(gains)),
                             fraction_improved=float(np.mean(gains > 1e-9)),
                             largest_losses="; ".join(
                                 f"{data.theory_labels[j].splitlines()[0]}: {gains[j]:+.3f} pp"
                                 for j in losses)))
    return rows


def plot_gain_summary(data):
    """Separate summary of typical gains, their breadth, and endpoint losses."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, PercentFormatter
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(len(data.models), 3, squeeze=False,
                                 figsize=(14, 2.9*len(data.models)+1.3))
        fig.subplots_adjust(left=.09, right=.98, top=.84, bottom=.13, hspace=.65, wspace=.45)
        for i, model in enumerate(data.models):
            gains = data.gain[i]
            median = np.median(gains, axis=0)
            improved = 100*np.mean(gains > 1e-9, axis=0)
            for ax, values in zip(axes[i, :2], (median, improved)):
                ax.step(data.thresholds, values, where="post", color="#2463D3", lw=2)
                ax.set_xlim(data.thresholds[0], data.thresholds[-1])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x/1000:g}k"))
                ax.set_xlabel("Completion-token threshold")
            axes[i, 0].axhline(0, color="#888888", lw=.8)
            axes[i, 0].set_ylabel(MODEL_LABELS.get(model, model)+"\nGain (pp)")
            axes[i, 1].set_ylim(0, 105)
            axes[i, 1].yaxis.set_major_formatter(PercentFormatter(100))
            ax = axes[i, 2]
            endpoint = gains[:, -1]
            losses = sorted((j for j, gain in enumerate(endpoint) if gain < -1e-9),
                            key=lambda j: endpoint[j])[:3]
            if losses:
                ax.barh(range(len(losses)), [endpoint[j] for j in losses], color=GAIN_COLORS[0])
                ax.set_yticks(range(len(losses)), [data.theory_labels[j].splitlines()[0] for j in losses])
                ax.invert_yaxis()
                for row, j in enumerate(losses):
                    ax.text(endpoint[j], row, f" {endpoint[j]:+.1f}", va="center", ha="left", color="white", fontsize=9)
            else:
                ax.text(.5, .5, "No theories lost accuracy", ha="center", transform=ax.transAxes)
                ax.set_yticks([])
            ax.axvline(0, color="#888888", lw=.8)
            ax.set_xlabel("Guided minus baseline (pp)")
            for ax in axes[i]:
                ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                for ax, title in zip(axes[i], ("Median gain across theories", "Fraction of theories improved",
                                               f"Largest losses at {data.thresholds[-1]/1000:g}k (up to 3)")):
                    ax.set_title(title, fontsize=11)
        fig.suptitle("How widespread are exploration gains?", fontsize=17, y=.97)
        fig.text(.5, .90, f"{len(data.theories)} theories · {_repeat_label(data)} · Guided minus baseline",
                 ha="center", fontsize=10)
        fig.text(.09, .035, "Strictly positive gains count as improved; ties do not. Losses use the final threshold; all summaries weight theories equally.", fontsize=9)
    return fig


def write_completion_heatmaps(paths, *, output, bin_tokens=400, skip_if_unpaired=False):
    """Read existing native runs and save both mockups, exact data and provenance.

    Output must be a new directory. With skip_if_unpaired, return an empty
    file mapping if some model/theory lacks a condition.
    """
    import matplotlib.pyplot as plt
    paths = [Path(p) for p in paths]
    runs = load_runs(paths)
    if skip_if_unpaired:
        baseline = {(r.model, r.theory_id) for r in runs if r.condition == "baseline"}
        guided = {(r.model, r.theory_id) for r in runs if r.condition == "guided"}
        if baseline != guided:
            return {}
    data = heatmap_data(runs, bin_tokens=bin_tokens)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    files = {}
    for name, plot in (("figure-2b-gain-heatmaps", plot_gain_heatmaps),
                       ("figure-2c-absolute-heatmaps", plot_absolute_heatmaps),
                       ("gain-summary-across-theories", plot_gain_summary)):
        figure = plot(data)
        try:
            for suffix in ("png", "pdf"):
                path = output/f"{name}.{suffix}"
                figure.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
                files[path.name] = str(path)
        finally:
            plt.close(figure)
    with (output/"heatmap-values.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "theory_id", "theory", "bin_start", "threshold", "baseline_percent", "guided_percent", "gain_pp", "baseline_runs", "guided_runs"])
        for i, model in enumerate(data.models):
            for j, theory in enumerate(data.theories):
                for k, threshold in enumerate(data.thresholds):
                    writer.writerow([model, theory, data.theory_labels[j].split('\n')[0], int(data.bin_edges[k]), int(threshold),
                                     data.baseline[i,j,k], data.guided[i,j,k], data.gain[i,j,k],
                                     data.repetitions[model,theory,"baseline"], data.repetitions[model,theory,"guided"]])
    rows = gain_summary_rows(data)
    with (output/"gain-summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/"provenance.json", dict(
        sources=[dict(path=str(p.resolve()), sha256=sha256(p.read_bytes()).hexdigest()) for p in paths],
        plot_module=dict(path=str(Path(__file__).resolve()), sha256=sha256(Path(__file__).read_bytes()).hexdigest()),
        models=list(data.models), theories=list(data.theories), exam_runs=len(runs), responses=sum(len(r.answers) for r in runs),
        threshold_count=len(data.thresholds), completion_cap=int(data.thresholds[-1]),
        bin_tokens=data.bin_tokens, bin_edges=data.bin_edges.tolist(),
        thresholds="Bin upper edges; colors show cumulative performance at that threshold, not within-bin frequencies or averages across thresholds.",
        scoring="original.correct and initial usage.completion_tokens; no final-answer recovery",
        aggregation="raw fraction correct per run, then equal run weights within each theory and condition",
        uncertainty_displayed=False, guide_selection="own_model", gain_colors=dict(loss=GAIN_COLORS[0], zero=GAIN_COLORS[1], gain=GAIN_COLORS[2]),
        gain_color_limits=[float(-max(10,10*ceil(np.max(np.abs(data.gain))/10))), float(max(10,10*ceil(np.max(np.abs(data.gain))/10)))],
        absolute_color_limits=[0,100]))
    files.update({name: str(output/name) for name in ("heatmap-values.csv", "gain-summary.csv", "provenance.json")})
    return files
