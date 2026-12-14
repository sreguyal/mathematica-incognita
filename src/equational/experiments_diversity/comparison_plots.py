"""Figures and readable tables for whole-pool model comparisons."""

from collections import defaultdict
import csv
import json


def _label(model):
    return {"openai/gpt-5.6-sol": "GPT-5.6 Sol", "anthropic/claude-sonnet-5": "Sonnet 5",
            "z-ai/glm-5.3": "GLM-5.3"}.get(model, model.rsplit("/", 1)[-1])


def comparison_figures(report, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch
    import numpy as np

    groups = defaultdict(list)
    for row in report["comparison_curves"]:
        groups[row["comparison_id"]].append(row)
    paths = {}
    for comparison, curves in groups.items():
        first = curves[0]
        models = list(dict.fromkeys(row["model"] for row in curves))
        if len(models) < 2:
            continue
        figure = Figure(figsize=(14, 10), constrained_layout=True)
        FigureCanvasAgg(figure)
        coverage, frequency, mixture, switching = figure.subplots(2, 2).flat
        colors = ["#2457a7", "#ae6532", "#24856d", "#8363ac"]
        for index, model in enumerate(models):
            color = colors[index % len(colors)]
            for view, style in (("all_checks", "-"), ("first_10_checks", "--")):
                selected = [r for r in curves if r["model"] == model and r["view"] == view]
                coverage.plot([r["pool_size"] for r in selected], [r["expected_distinct"] for r in selected],
                              style, color=color, label=_label(model) if view == "all_checks" else None)
            spectrum = [r for r in report["frequency_spectrum"] if r["comparison_id"] == comparison
                        and r["model"] == model and r["view"] == "all_checks"]
            frequency.plot([r["runs_containing"] for r in spectrum], [r["statements"] for r in spectrum],
                           marker=".", color=color, label=_label(model))
        coverage.set(title="Coverage: all checks (solid), first 10 (dashed)",
                     xlabel="Explorations pooled", ylabel="Expected distinct resolved statements", ylim=(0, None))
        frequency.set(title="Frequency in the shared observed catalog",
                      xlabel="Runs containing a resolved statement (0 = other models only)",
                      ylabel="Distinct statements", ylim=(0, None))
        coverage.legend(frameon=False)
        frequency.legend(frameon=False)
        for axis in (coverage, frequency):
            axis.grid(alpha=.2)
        mixed = [r for r in report["mixed_pools"] if r["comparison_id"] == comparison and r["view"] == "all_checks"]
        labels = [" + ".join(_label(m) for m in r["allocation"]) + f"\n{r['pool_size']} total runs" for r in mixed]
        gains = [r["gain_over_best_single"] for r in mixed]
        mixture.bar(range(len(mixed)), gains, color=["#24856d" if value >= 0 else "#ae6532" for value in gains])
        mixture.axhline(0, color="#444444", linewidth=.8)
        mixture.set(title="Mixed pool minus best pure pool of the same size",
                    ylabel="Additional distinct resolved statements", xticks=range(len(mixed)), xticklabels=labels)
        mixture.tick_params(axis="x", labelrotation=25, labelsize=8)
        if not mixed:
            mixture.text(.5, .5, "Insufficient runs for 5-per-model mixtures", ha="center", transform=mixture.transAxes)
        matrix = np.full((len(models), len(models)), np.nan)
        positions = {model: i for i, model in enumerate(models)}
        for row in report["model_switches"]:
            if row["comparison_id"] == comparison and row["view"] == "all_checks":
                matrix[positions[row["base_model"]], positions[row["next_model"]]] = row["switch_gain"]
        finite = matrix[np.isfinite(matrix)]
        scale = max(1, max(abs(finite), default=1))
        mesh = switching.imshow(matrix, cmap="BrBG", vmin=-scale, vmax=scale)
        for i, j in np.ndindex(matrix.shape):
            if np.isfinite(matrix[i, j]):
                switching.text(j, i, f"{matrix[i, j]:+.2f}", ha="center", va="center",
                               color="white" if abs(matrix[i, j]) > scale * .65 else "black")
        switching.set(title="Extra yield from switching after 5 runs",
                      xlabel="Model used for the next run", ylabel="Model used for the existing pool",
                      xticks=range(len(models)), yticks=range(len(models)),
                      xticklabels=[_label(m) for m in models], yticklabels=[_label(m) for m in models])
        figure.colorbar(mesh, ax=switching, shrink=.8, label="Switching minus continuing with the same model")
        figure.suptitle(f"{first['theory_name']} · checker-resolved statements\n"
                       "Exact means over observed pools; equal run counts, with actual effort reported separately", fontsize=13)
        for suffix in ("png", "pdf"):
            figure.savefig(output / f"model_comparison_{comparison}.{suffix}", dpi=160)

        # Preserve which statements occur together, with columns grouped by model.
        runs = [r for model in models for r in report["runs"] if r["model"] == model
                and (r["theory_id"], r["condition_id"]) == (first["theory_id"], first["condition_id"])]
        positions = {run["run_id"]: i for i, run in enumerate(runs)}
        statements, cells = {}, defaultdict(dict)
        for query in report["queries"]:
            if query["run_id"] in positions and query["valid_request"]:
                key = query["statement_key"]
                statements.setdefault(key, {"conclusion": query["conclusion"], "assumptions": query["assumptions"]})
                value = 2 if query["status"] in {"proved", "refuted"} else 1
                cells[key][query["run_id"]] = max(value, cells[key].get(query["run_id"], 0))
        keys = sorted(statements, key=lambda key: (-sum(v == 2 for v in cells[key].values()), -len(cells[key]), key))
        fields = ["statement_key", "conclusion", "assumptions", *positions]
        with (output / f"statement_incidence_{comparison}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for key in keys:
                writer.writerow({"statement_key": key, "conclusion": statements[key]["conclusion"],
                                 "assumptions": json.dumps(statements[key]["assumptions"]),
                                 **{run: cells[key].get(run, 0) for run in positions}})
        incidence = Figure(figsize=(13, 10), constrained_layout=True)
        FigureCanvasAgg(incidence)
        axis = incidence.subplots()
        if keys:
            values = np.array([[cells[key].get(run, 0) for run in positions] for key in keys])
            axis.imshow(values, aspect="auto", interpolation="nearest", vmin=0, vmax=2,
                        cmap=ListedColormap(["#f6f6f4", "#e4b450", "#247e75"]))
        start, ticks = 0, []
        for model in models:
            count = sum(run["model"] == model for run in runs)
            ticks.append(start + (count - 1) / 2)
            start += count
            if start < len(runs):
                axis.axvline(start - .5, color="#444444", linewidth=1)
        axis.set(title=f"{first['theory_name']} · statement-by-run incidence ({len(keys)} statements)",
                 xlabel="Each column is one exploration, grouped by model", ylabel="Statements, most frequent first",
                 xticks=ticks, xticklabels=[_label(model) for model in models])
        axis.legend(handles=[Patch(color="#247e75", label="Resolved"), Patch(color="#e4b450", label="Investigated, unresolved"),
                             Patch(color="#f6f6f4", label="Not submitted")], loc="upper center", bbox_to_anchor=(.5, -.07), ncol=3)
        for suffix in ("png", "pdf"):
            incidence.savefig(output / f"statement_incidence_{comparison}.{suffix}", dpi=160)
        paths[comparison] = {"comparison": f"model_comparison_{comparison}.png",
                             "incidence": f"statement_incidence_{comparison}.png"}
    return paths


def comparison_markdown(report, paths):
    if not paths:
        return []
    lines = ["## Pooled model comparison", "",
             "Coverage counts distinct normalized statements proved or refuted by the checker. "
             "Mixed pools use five runs per component model and are compared with a pure pool of the same total size. "
             "The strongest pure baseline is chosen from all available models with enough runs. "
             "Switching adds an independently generated exploration; the new model does not see the existing pool. "
             "These are exact descriptive means over the recorded runs, not independent pairwise observations or confidence intervals.", "",
             "The first-10-checks view truncates each run at its tenth submitted checker call before deduplication or resolution. "
             "Runs that stop earlier retain their actual submissions. Effort columns report expected usage of complete runs, "
             "including their final accounts; they are not measurements of the truncated prefix. "
             "Equal run counts and identical caps need not imply equal spend.", ""]
    for comparison, figures in paths.items():
        curves = [r for r in report["comparison_curves"] if r["comparison_id"] == comparison]
        lines.extend((f"### {curves[0]['theory_name']}", "",
                      "| Model | View | One run | Five runs | Ten runs |", "| --- | --- | ---: | ---: | ---: |"))
        for model in dict.fromkeys(r["model"] for r in curves):
            for view in ("all_checks", "first_10_checks"):
                rows = {r["pool_size"]: r for r in curves if r["model"] == model and r["view"] == view}
                values = [f"{rows[k]['expected_distinct']:.2f}" if k in rows else "—" for k in (1, 5, 10)]
                lines.append(f"| {_label(model)} | {view} | " + " | ".join(values) + " |")
        lines.extend(("", "| Mixed pool | View | Coverage | Best pure coverage | Gain over best pure | Expected full-run checks |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"))
        for row in report["mixed_pools"]:
            if row["comparison_id"] == comparison:
                label = " + ".join(f"{n} {_label(m)}" for m, n in row["allocation"].items())
                lines.append(f"| {label} | {row['view']} | {row['expected_distinct']:.2f} | "
                             f"{row['best_single_coverage']:.2f} ({_label(row['best_single_model'])}) | "
                             f"{row['gain_over_best_single']:+.2f} | {row['expected_full_run_checks']:.1f} |")
        lines.extend(("", f"![Model pool comparison]({figures['comparison']})", "",
                      f"![Statement incidence]({figures['incidence']})", "",
                      f"[Statement-by-run data](statement_incidence_{comparison}.csv): 0 = absent, "
                      "1 = investigated without resolution in that run, 2 = proved or refuted. "
                      "Frequency zero means the statement was resolved by another model in this recorded pool.", ""))
    return lines
