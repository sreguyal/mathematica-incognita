"""Completion curves from version-2 experiment run.json files.

The public stages are load_runs, completion_curve/estimate, plot_by_theory,
plot_combined, and write_completion_plots. See docs/completion_curves.md.
Only original answers and initial provider completion tokens enter the curves.
"""

from bisect import bisect_right
from collections import defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
from math import sqrt
from statistics import mean, variance

from equational.evaluation.statistics import mean_and_standard_error
from equational.persistence import write_json


# Shared presentation defaults; both plotting functions return editable Figures.
COLORS = {"baseline": "#596575", "guided": "#2463D3"}
LABELS = {"baseline": "Baseline", "guided": "Own-model guide"}
MODEL_ORDER = {"openai/gpt-5.6-sol": 0, "anthropic/claude-sonnet-5": 1, "z-ai/glm-5.3": 2}
RUN_STYLES = ("-", (0, (5, 2.5)), (0, (1, 1.8)), "-.")
STYLE = {"font.family": "DejaVu Sans", "font.size": 11, "pdf.fonttype": 42,
         "axes.titleweight": "bold"}


@dataclass(frozen=True)
class Answer:
    question_id: str
    correct: bool
    status: str
    completion_tokens: int


@dataclass(frozen=True)
class ExamRun:
    run_id: str
    model: str
    theory_id: str
    theory: str
    condition: str
    repetition: int
    guide_id: str | None
    cap: int
    answers: tuple[Answer, ...]


def load_runs(paths, *, guide_author=None):
    """Load complete native runs, selecting own-model guides by default.

    Set guide_author to select transfer guides from one explicit author instead.

    Refuse missing questions/usage, duplicate runs, reused guides, changed exams,
    mixed caps, and incompatible budget settings instead of silently pooling them.
    ``repetition`` is local to a run.json; run_id disambiguates separate launches.
    """
    runs, run_ids, panels, guide_ids, guide_origins, reasoning = [], set(), {}, set(), set(), {}
    guide_caps = set()
    for path in paths:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format_version") != 2:
            raise ValueError(f"{path}: expected format_version 2; see docs/completion_curves.md")
        if data["status"] != "completed":
            raise ValueError(f"{path}: cannot plot an incomplete experiment")
        if data["run_id"] in run_ids:
            raise ValueError("duplicate experiment run_id")
        run_ids.add(data["run_id"])
        plan = data["plan"]
        if len(data["predictions"]) != plan["baseline_calls"] + plan["assisted_calls"]:
            raise ValueError("prediction count does not match the completed plan")
        theories = {t["id"]: t for t in data["theories"]}
        if len(theories) != len(data["theories"]):
            raise ValueError("duplicate theory record")
        for theory in theories.values():
            panel = {q["id"]: q["truth"] for q in theory["questions"]}
            if not panel or len(panel) != len(theory["questions"]):
                raise ValueError("empty or duplicate question panel")
            if panels.setdefault(theory["id"], panel) != panel:
                raise ValueError("question panel or truth changed for the same theory")
        guides = {g["id"]: g for g in data["guides"]}
        groups = defaultdict(list)
        for row in data["predictions"]:
            model, theory_id, guide_id = row["receiver"], row["theory_id"], row["guide_id"]
            if guide_id is not None:
                guide = guides[guide_id]
                if guide["author"] != (guide_author or model):
                    continue
                guide_caps.add(plan["protocol"].get("guide_max_tokens"))
                if guide["theory_id"] != theory_id or guide["repetition"] != row["repetition"]:
                    raise ValueError("guide does not match prediction theory/repetition")
            condition = "baseline" if guide_id is None else "guided"
            if row["condition"] != condition:
                raise ValueError("condition disagrees with guide_id")
            if type(row["repetition"]) is not int or row["repetition"] < 0:
                raise ValueError("invalid repetition")
            budget = row["budget"]
            # Reject historical charged-input or budget-prompted runs.
            if budget.get("charge_guide_input", False) or budget.get("budget_cue", False):
                raise ValueError("completion plots require free guide input and no budget cue")
            policy = plan["receivers"][model]
            cap = budget["completion_limit"]
            if cap != policy["max_tokens"]:
                raise ValueError("question completion cap differs from receiver policy")
            if reasoning.setdefault(model, policy["reasoning"]) != policy["reasoning"]:
                raise ValueError("receiver reasoning policy changed between runs")
            original = row["original"]
            if (original["status"] not in ("valid", "invalid", "truncated")
                    or type(original["correct"]) is not bool
                    or (original["correct"] and original["status"] != "valid")):
                raise ValueError("invalid original scoring or failed request")
            tokens = (row.get("usage") or {}).get("completion_tokens")
            if type(tokens) is not int or not 0 <= tokens <= cap:
                raise ValueError("missing or out-of-range completion token usage")
            if panels[theory_id].get(row["question_id"]) != row["truth"]:
                raise ValueError("prediction question/truth differs from the frozen panel")
            key = model, theory_id, condition, row["repetition"], guide_id, cap
            groups[key].append(Answer(row["question_id"], original["correct"], original["status"], tokens))
        seen = set()
        for (model, theory_id, condition, repetition, guide_id, cap), answers in groups.items():
            identity = model, theory_id, condition, repetition
            if identity in seen:
                raise ValueError("multiple guides or caps for one exam repetition")
            seen.add(identity)
            if (len(answers) != len(panels[theory_id])
                    or {a.question_id for a in answers} != set(panels[theory_id])):
                raise ValueError("missing or duplicate questions in an exam repetition")
            if guide_id is not None:
                guide = guides[guide_id]
                source = guide.get("source", {})
                origin = (model, theory_id, source.get("source_artifact_id") or guide.get("artifact_id")
                          or source.get("file_sha256") or guide_id)
                if (model, guide_id) in guide_ids or origin in guide_origins:
                    raise ValueError("reused guide is not an independent exploration repetition")
                guide_ids.add((model, guide_id))
                guide_origins.add(origin)
            runs.append(ExamRun(data["run_id"], model, theory_id, theories[theory_id]["name"],
                                condition, repetition, guide_id, cap, tuple(answers)))
        # A missing entire baseline exam must not disappear from the denominator.
        if plan["protocol"]["include_baseline"]:
            expected = {(m, t, "baseline", r) for m in plan["receivers"] for t in theories
                        for r in range(plan["protocol"]["repetitions"])}
            if not expected.issubset(seen):
                raise ValueError("missing planned baseline repetition")
        for guide in guides.values():
            if guide_author is not None and guide["author"] != guide_author:
                continue
            if guide_author is not None and plan["protocol"]["guide_pairing"] == "all":
                recipients = plan["receivers"]
            else:
                recipients = [guide["author"]] if guide["author"] in plan["receivers"] else []
            for recipient in recipients:
                if (recipient, guide["theory_id"], "guided", guide["repetition"]) not in seen:
                    raise ValueError("missing planned guided repetition")
    if not runs:
        raise ValueError("no baseline or selected guided runs to plot")
    if len({r.cap for r in runs}) != 1:
        raise ValueError("plot inputs must use the same completion cap")
    if len(guide_caps) > 1:
        raise ValueError("plot inputs must use the same guide maximum, including whether a cutoff was applied")
    theory_sets = [{r.theory_id for r in runs if r.model == model and r.condition == condition}
                   for model, condition in {(r.model, r.condition) for r in runs}]
    if any(s != theory_sets[0] for s in theory_sets):
        raise ValueError("models and conditions must cover the same theories")
    launch_order = {r.run_id: i for i, r in enumerate(runs)}
    return sorted(runs, key=lambda r: (r.model, r.theory, r.condition, launch_order[r.run_id], r.repetition))


def completion_curve(run, thresholds):
    """Fraction of ALL exam questions correct and completed by each threshold."""
    times = sorted(a.completion_tokens for a in run.answers if a.correct)
    return [bisect_right(times, threshold)/len(run.answers) for threshold in thresholds]


def estimate(runs, thresholds):
    """Equal-theory mean and one SE for a single model and condition.

    Average repeats within theories, then theories equally. SE propagates each
    theory's sample variance of run curves / number of runs. Singleton SE is None.
    """
    if len({(r.model, r.condition) for r in runs}) != 1:
        raise ValueError("estimate needs one model and one condition")
    values = defaultdict(list)
    for run in runs:
        values[run.theory_id].append(completion_curve(run, thresholds))
    statistics = [mean_and_standard_error([[curve[i] for curve in curves] for curves in values.values()])
                  for i in range(len(thresholds))]
    return [p[0] for p in statistics], [p[1] for p in statistics]


def curve_grid(runs):
    """All jumps, plus zero and the common cap; no interpolation/smoothing."""
    return sorted({0, runs[0].cap, *(a.completion_tokens for r in runs for a in r.answers if a.correct)})


def _axes_style(ax, cap):
    from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter
    ax.set_xlim(0, cap * 1.01)
    ax.set_ylim(0, 102)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: "0" if x == 0 else f"{x/1000:g}k"))
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.grid(color="#E4E8EE", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelbottom=True, labelsize=12)


def _legend(runs, individual=False):
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], color=color, lw=2.5, label=LABELS[condition])
               for condition, color in COLORS.items() if any(r.condition == condition for r in runs)]
    if individual:
        counts = defaultdict(int)
        for r in runs:
            counts[r.model, r.theory_id, r.condition] += 1
        handles += [Line2D([0], [0], color="#344050", linestyle=_run_style(i),
                           label=f"Run {i+1}") for i in range(max(counts.values()))]
    return handles


def _run_style(index):
    return RUN_STYLES[index] if index < len(RUN_STYLES) else (0, (index+2, 1, 1, 1))


def plot_by_theory(runs):
    """One panel per theory/model, with a separate step curve for every run."""
    import matplotlib.pyplot as plt
    models = sorted(dict.fromkeys(r.model for r in runs),
                    key=lambda model: MODEL_ORDER.get(model, len(MODEL_ORDER)))
    theories = list(dict.fromkeys(r.theory_id for r in runs))
    with plt.rc_context(STYLE):
        height = 3.4*len(theories)+1.55
        fig, axes = plt.subplots(len(theories), len(models), squeeze=False,
                                 figsize=(5.5*len(models), height), sharex=True, sharey=True)
        fig.subplots_adjust(left=.08, right=.98, top=1-.85/height, bottom=1.15/height, hspace=.5, wspace=.16)
        for ax, model in zip(axes[0], models):
            position = ax.get_position()
            fig.text((position.x0+position.x1)/2, 1-.27/height, model.split('/')[-1],
                     ha="center", va="center", fontsize=16, fontweight="bold")
        for i, theory in enumerate(theories):
            for j, model in enumerate(models):
                ax = axes[i, j]
                selected = [r for r in runs if r.model == model and r.theory_id == theory]
                xs = curve_grid(selected)
                _axes_style(ax, selected[0].cap)
                for condition, color in COLORS.items():
                    for k, run in enumerate(r for r in selected if r.condition == condition):
                        ax.step(xs, [100*y for y in completion_curve(run, xs)], where="post", color=color,
                                linestyle=_run_style(k), lw=1.8, alpha=.9)
                if j == 0:
                    theory_label = selected[0].theory.replace("pair-", "theory-", 1)
                    ax.set_title(f"{theory_label} · {len(selected[0].answers)} questions",
                                 loc="left", fontsize=12, pad=10)
            axes[i, len(models)//2].set_xlabel("Token threshold per question", fontsize=14, labelpad=6)
        fig.supylabel("Correct answers / all questions", x=.01, fontsize=14)
        fig.legend(handles=_legend(runs, True), loc="lower center", ncol=5, frameon=False,
                   bbox_to_anchor=(.5, .04/height), fontsize=14)
    return fig


def within_theory_spread(runs, thresholds):
    """Root mean sample variance across theories, without SE scaling.

    Each theory has equal weight regardless of its number of repeats. Spread
    is unavailable if any theory has fewer than two independent runs.
    """
    groups = defaultdict(list)
    for run in runs:
        groups[run.theory_id].append(completion_curve(run, thresholds))
    if not groups or any(len(curves) < 2 for curves in groups.values()):
        return [None] * len(thresholds)
    return [sqrt(mean(variance(curve[j] for curve in curves)
                      for curves in groups.values())) for j in range(len(thresholds))]


def plot_combined(runs):
    """Equal-theory means with pointwise 95% hierarchical-bootstrap intervals."""
    from equational.evaluation.completion_hierarchical_bootstrap import plot_hierarchical
    figure, _ = plot_hierarchical(runs)
    return figure


def write_completion_plots(paths, *, output, resume=False):
    """Offline pipeline: validate/load JSON, save both PNG/PDF figures and CSV data.

    Output must be new unless the experiment runner resumes its derived plots.
    """
    paths = [Path(p) for p in paths]
    runs = load_runs(paths)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=resume)
    import matplotlib.pyplot as plt
    files = {}
    for stem, plot in (("completion-curves-by-theory-and-run", plot_by_theory),
                       ("completion-curves-equal-theories-bootstrap-95", plot_combined)):
        if plot is plot_combined:
            from equational.evaluation.completion_hierarchical_bootstrap import plot_hierarchical
            figure, bootstrap_rows = plot_hierarchical(runs)
        else:
            figure = plot(runs)
        try:
            for suffix in ("png", "pdf"):
                path = output / f"{stem}.{suffix}"
                figure.savefig(path, dpi=190, facecolor="white", bbox_inches="tight")
                files[path.name] = str(path)
        finally:
            plt.close(figure)
    summaries = [dict(run_id=r.run_id, model=r.model, theory=r.theory, theory_id=r.theory_id,
                      condition=r.condition, repetition=r.repetition, guide_id=r.guide_id,
                      questions=len(r.answers), correct=sum(a.correct for a in r.answers),
                      accuracy=mean(a.correct for a in r.answers),
                      mean_completion_tokens=mean(a.completion_tokens for a in r.answers),
                      truncated=sum(a.status == "truncated" for a in r.answers),
                      invalid=sum(a.status == "invalid" for a in r.answers)) for r in runs]
    points = []
    for model in dict.fromkeys(r.model for r in runs):
        selected = [r for r in runs if r.model == model]
        xs = curve_grid(selected)
        for condition in COLORS:
            group = [r for r in selected if r.condition == condition]
            if not group:
                continue
            for theory in [None, *dict.fromkeys(r.theory_id for r in group)]:
                subset = [r for r in group if theory is None or r.theory_id == theory]
                ys, errors = estimate(subset, xs)
                spread = within_theory_spread(subset, xs)
                points.extend(dict(model=model, condition=condition, theory_id=theory or "equal_theory_mean",
                                   threshold=x, mean_accuracy=y, standard_error=e, within_theory_spread=s)
                              for x, y, e, s in zip(xs, ys, errors, spread))
    for name, rows in (("run-summary.csv", summaries), ("curve-points.csv", points),
                       ("bootstrap-intervals.csv", bootstrap_rows)):
        with (output / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        files[name] = str(output / name)
    write_json(output / "provenance.json", {
        "sources": [{"path": str(p.resolve()), "sha256": sha256(p.read_bytes()).hexdigest()} for p in paths],
        "runs": len(runs), "questions": sum(len(r.answers) for r in runs), "completion_cap": runs[0].cap,
        "guide_selection": "own_model", "scoring": "original.correct; no final-answer recovery",
        "tokens": "initial usage.completion_tokens, including reasoning and visible output",
        "weighting": "raw questions within run; equal runs within theory; equal theories",
        "uncertainty": "pointwise 95% hierarchical theory/run percentile bootstrap intervals",
        "bootstrap_resamples": 10000, "bootstrap_seed": 0,
        "resampling": "paired theory draws; independent whole-run resampling within each theory occurrence and condition",
        "bootstrap_intervals": "bootstrap-intervals.csv; fractions; gain is guided minus baseline",
        "singleton_standard_error": None})
    files["provenance.json"] = str(output / "provenance.json")
    return files
